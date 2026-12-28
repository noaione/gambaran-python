# safety and speedup audit

findings from scanning `gambaran-kerangka`, `gambaran-dasar`, `gambaran-operasi`, `gambaran` and `gambaran-python` (test modules excluded). line numbers are from `0d683e0` plus the pending `zune-*` / `jxl-rs` bump and `hdr.rs` / `tiff/codecs.rs` edits.

note: `info.extra.max_pixels` is not enforced anywhere inside `gambaran-kerangka/src/`.

## bugs, overflows and panics

### data corruption and silent wrong output

- [x] `crates/gambaran-operasi/src/icc.rs:770-791` — `Pipeline::apply` hardcodes `SampleType::Integer` for `load_into` and `store_into` on `Plan::Floats` even when `depth == 32`. `f32` bytes are decoded and re-encoded as `u32`. pass `raster.sample()`.
- [x] `crates/gambaran-operasi/src/convert.rs:328-334` — `shuffle` calls `raster_of` instead of `raster_with(..., raster.sample(), ...)`, turning `i8`/`i16`/`i32`/`u32` rasters into unsigned or float.
- [x] `crates/gambaran-operasi/src/fixed.rs:356-357,389` — `fixed::takes` skips `!raster.signed`, so signed 8-bit (`i8`) is resampled as `u8` and returned via `raster_of`. require `raster.sample() == SampleType::Integer`.
- [x] `crates/gambaran-operasi/src/resize.rs:1013,1022-1028` — `each_channel` wraps per-channel planes and the output with `raster_of`, dropping `signed` and 32-bit integer `SampleType`. use `raster_with(..., raster.sample(), ...)`.
- [x] `crates/gambaran-operasi/src/tone.rs:104-107,161-162,352-356` and `crates/gambaran-operasi/src/resize.rs:802-806` — `pq_eotf` and `Curve::decode(Pq)` divide by `c2 - c3 * p`, which turns `<= 0` when `coded > 1.0` (out-of-gamut `jz::to_xyz` or extended-range floats), producing `inf`/`NaN`. `tone.rs:162` (`j / (1.0 + D - D * j)`) divides by zero near `j = -0.7857`, and `tone.rs:353` yields `inf / inf = NaN` if `moved` holds `inf`. clamp inputs to `[0.0, 1.0]`, clamp `j >= 0.0`, and guard non-finite `over`.
- [x] `crates/gambaran-kerangka/src/formats/avif/mod.rs:1092-1101` — `leb128()` shifts big-endian (`(value << 7) | ...`) instead of little-endian base-128 (`(byte & 0x7f) << (index * 7)`) and has no byte-count or overflow guard.
- [x] `crates/gambaran-kerangka/src/formats/tiff/mod.rs:3377,3515-3545` — `palette_indices` and the JPEG branch of `ycbcr_planes` skip `chunks.is_sparse(index)`, reading from offset 0 (the TIFF header) instead of zero-filling.
- [x] `crates/gambaran-kerangka/src/formats/tiff/mod.rs:214,234,261,266,514,1703,1725-1730,2318-2333,3361,3500` — `layout_of()` truncates `LONG` tags (`SAMPLES_PER_PIXEL`, `COMPRESSION`, `PHOTOMETRIC`, `FILL_ORDER`, `PREDICTOR`) with `as u16`, while decode reads some as `usize` (e.g. `65537` probes as `1` and decodes as `65537`). use `number_u16` (returns `u16::MAX` on overflow).
- [~] `crates/gambaran/src/edit.rs:292-294` — intentional: `tests/test_edit.py::test_unsigned_32_bit_colour_keeps_its_samples` explicitly tests unsigned 32-bit `RGB`/`RGBA` from `from_array`.

### overflow, underflow and panics on crafted inputs

- [x] `crates/gambaran-kerangka/src/formats/bmp.rs:351-364` — `stored_height.abs()` panics in debug on `i32::MIN` and wraps to `i32::MIN` (`<= MAX_SIDE`) in release, bypassing the check. use `stored_height.unsigned_abs()`.
- [x] `crates/gambaran-kerangka/src/formats/bmp.rs:617,1110-1115` — `header_ico()` divides `header.height /= 2` without rejecting `0`, so `stored_height = 1` gives height `0` and underflows `height - 1 - row` in `rle_walk`.
- [x] `crates/gambaran-kerangka/src/formats/avif/mod.rs:1066-1086` — trailing byte with `extension = 1, has_size = 0` sets `at = payload.len() + 1`, so `payload.len() - at` underflows. use `checked_sub`.
- [x] `crates/gambaran-kerangka/src/formats/heif.rs:128-136` — `(i64::from(coded) - i64::from(shown)) * i64::from(denominator)` overflows `i64` on large `clap` denominators. compute in `i128`.
- [x] `crates/gambaran-kerangka/src/gainmap.rs:122-125` — `quoted[1..]` panics if the first char after `hdrgm:<name>=` is multi-byte UTF-8. restrict quote to `'"' | '\''` or use `quote.len_utf8()`.
- [x] `crates/gambaran-kerangka/src/formats/tiff/fax.rs:534` — `(self.above[above] + offset).saturating_sub(3)` overflows `u32` when `width >= u32::MAX - 5`. use `saturating_add`.
- [x] `crates/gambaran-operasi/src/convert.rs:421-434` — `expand_palette` panics on `palette.width == 0` (`chunks_exact(0)`), sends `depth == 32` into `_ => look_up::<8>`, and does not validate `indices.bit_depth == 8`.
- [x] `crates/gambaran-operasi/src/convert.rs:329` — `shuffle` dispatches `sample_bytes(depth) == 3` (`depth` 17..=24) into `_ => inputs!(4)`, indexing `opaque[3]` on a 3-byte vec, and silently truncates `> 4` channels.
- [x] `crates/gambaran-operasi/src/convert.rs:553-554,572,868-869` and `crates/gambaran-operasi/src/resize.rs:1098` — `scale` does `depth - 8` (underflows if `< 8`); `shrink` divides by `width` without checking `width > 0` and shifts without bounds; `1 << sub` has no range check (`0..=4`).
- [~] minor defensive shifts: `filter.rs:513` (`!0u8 << self.coarse.min(7)`) and `upsample.rs:102` (`1u32 << bits.min(31)`) fixed; `convert.rs:76,152,162` (`depth - 1`) left as-is (internal helpers).
- [x] unchecked dimension, buffer-size and offset math:
  - [x] `crates/gambaran-kerangka/src/formats/bmp.rs:495-500,887-888,948`.
  - [x] `crates/gambaran-kerangka/src/formats/icns.rs:114-120`.
  - [x] `crates/gambaran-kerangka/src/formats/jls.rs:253-266` (also validates `decoded.samples.len()` and `bits_per_sample == 0`).
  - [x] `crates/gambaran-kerangka/src/formats/hdr.rs:397-399`.
  - [x] `crates/gambaran-kerangka/src/formats/pfm.rs:222-224`.
  - [x] `crates/gambaran-kerangka/src/formats/webp/mod.rs:854` (`Still::allocate`).
  - [x] `crates/gambaran-kerangka/src/animation/apng.rs:700-710` (`background()`).
  - [x] `crates/gambaran-kerangka/src/animation/webp.rs:553-554,595-597` (`riff_size` and `ANMF` frame size cap).
  - [x] `crates/gambaran-kerangka/src/animation/sequence.rs:266`.
  - [x] `crates/gambaran-dasar/src/raster.rs:63,240`.
  - [x] `crates/gambaran-python/src/lib.rs:58-68` (`Plane::new` stride math).
  - [x] `crates/gambaran-kerangka/src/formats/tiff/mod.rs:3023-3048` and `read_samples`, `lerc_native`, `jpeg2000_raster`, `ycbcr_planes`, `palette_indices`, `palette_buffer`, `ycbcr_to_rgb` (`Chunks::new` already checks `expected` via `u64` + `try_from` and clamps chunk dimensions).
  - [x] `crates/gambaran-dasar/src/convert.rs:88` and `crates/gambaran-operasi/src/convert.rs:230,286,661,667`.
- [x] zero-dimension and empty-input panics on direct Rust API calls (or 0-size auxiliary images):
  - `crates/gambaran-operasi/src/ops.rs:46,96,105,130-132,167,258,302-306` (`filled`, `lut`, `histogram`, `extract`, `flatten`, `inside`).
  - `crates/gambaran-operasi/src/tone.rs:376` (`threads.clamp(1, height)` when `height == 0`).
  - `crates/gambaran-operasi/src/filter.rs:71,75,167,180` (`median`, `extreme_of`).
  - `crates/gambaran-operasi/src/icc.rs:252-256` (`each == 0` -> `chunks(0)`).
  - `crates/gambaran-operasi/src/resize.rs:186-197,220,541` (`taps`, `fill_blocks`, `separable_lines`).
  - `crates/gambaran-dasar/src/upsample.rs:78` (`resample` checks `from_width == 0 || from_height == 0`).
  - `crates/gambaran/src/gain.rs:67` (`map_width == 0 || map_height == 0`).

### resource exhaustion, OOM and stack overflow

- [x] `crates/gambaran-kerangka/src/formats/png.rs:260-285` — `fdeflate::decompress_to_vec_bounded(&compressed, MAX_ICC_BYTES)` with 16 MiB cap.
- [x] unvalidated `Vec::with_capacity` from untrusted headers:
  - `crates/gambaran-kerangka/src/animation/apng.rs:132-145` (`acTL.num_frames`).
  - `crates/gambaran-kerangka/src/formats/isobmff.rs:487-501` (`iref` v1 `count`).
  - `crates/gambaran-kerangka/src/formats/png.rs:264-277,311-314,717-730` (`iCCP`, `eXIf`, `PLTE`, `tRNS`).
  - `crates/gambaran-kerangka/src/formats/jp2.rs:1358` (`pclr` entries × components).
  - `crates/gambaran-kerangka/src/formats/ico.rs:160-175` (directory count).
- [x] `crates/gambaran-kerangka/src/formats/jp2.rs:563-565,1235-1236` — `MAX_JP2_DEPTH = 16` recursion cap on nested `jp2h` boxes.

## speedups

- [x] `crates/gambaran-operasi/src/convert.rs:268-334` — gray to RGB/RGBA (`jpeg-gray` 25.7 → 14.3 ms, 0.77x → 1.39x vs Pillow; `png-gray` 32.9 → 22.7 ms): skipped zero-fill and added NEON/scalar fast paths for 8-bit `[0,0,0]`, `[0,0,0,1]`, and `[0,1,2,3]`.
- [x] `crates/gambaran-operasi/src/convert.rs:397-442` — palette to RGB/RGBA (`png-palette` 24.8 → 17.5 ms, 1.16x → 1.62x vs Pillow; `gif` 48.0 → 40.2 ms): vectorizable max scan, no zero-fill, and fast `look_up_rgb8`/`look_up_rgba8` stores.
- [~] `crates/gambaran-kerangka/src/formats/tiff/codecs.rs:103-140` and `tiff/mod.rs` — hoisted `row_values` in `palette_indices`, reused `ruzstd::decoding::FrameDecoder` on `DecompressState`, replaced `unpack_bits_row`'s per-row `vec![0u32; samples]` with stack `[0u32; 8]` (heap only if `predictor == 2 && samples > 8`), reused `jpeg_raster_into` + `strip_rgb`/`scratch` in `ycbcr_planes`, and dropped the intermediate `Vec<u8>` copy in `palette_buffer`. left: `zune_inflate::StreamingDecoder` reuse (no `reset()` API upstream).
- [x] `crates/gambaran-operasi/src/icc.rs:753-760` — borrow `&raster.data` directly when `!alpha && raster.channels == from`; `Leg::bytes` takes `&[u8]`.
- [x] `crates/gambaran-operasi/src/convert.rs:521-522` — `yuv_to_rgb` borrows `&[&[u8]]` and `full_chroma` returns `Cow<'a, [u8]>` so Y and unsubsampled U/V are zero-copy.
- [x] `crates/gambaran-kerangka/src/formats/gif/codecs.rs:250-260,540-590,800-810` — `Cursor::sub_block` returns `Option<&'a [u8]>` (no per-block `Vec`) and `rgba_into` uses a 256-entry RGBA table per frame.
- [~] `crates/gambaran-kerangka/src/formats/png.rs:873-918,1310-1370` — unrolled 1-bit `unpack_line`. kept `check_png_complete` (needed so cut files are refused even when `zune-png` keeps partial rows) and `vec![0u8; size]` (avoids passing uninit `&mut [u8]` into `zune-png::decode_into`).
- [x] `crates/gambaran-kerangka/src/formats/webp/mod.rs:368-425` and `animation/webp.rs:180-210,395-405` — cached `output_format_source` once in `image_info`, cached `Arc<[u8]>` on animation `Source`, and copied whole rows when `!blend` in `Canvas::draw`.
- [~] `crates/gambaran-kerangka/src/formats/icns.rs:59,170,250`, `heif.rs:54-60,320-329`, `jxr.rs:69,138-196`, `avif/av2.rs:117`, `avif/mod.rs:520-550` — done: `jxr` reuses `image.data` zero-copy on little-endian (in-place BGR swap, only `F16` allocates), `heif` `tight8`/`tight16` pre-allocate exact capacity and copy rows, `icns` reads PNG `IHDR` size without copying payload, and `avif` grid decoding reuses one `Decoder` via `dav1d_flush` (both `dav1d` and `rav1d`). left: `heif`/`jxr`/`av2` probe `read_all()` (upstream `hpvcd`, `openreadout_jpegxr`, and `tealdust` probe APIs are slice-only).
- [x] per-row allocations: `crates/gambaran-operasi/src/resize.rs:459-461,902-904` (`Lines::load`/`Light::load`), `ops.rs:249` (`paste`), `filter.rs:69,76` (`median`), `tone.rs:309-310` (`map`), `fixed.rs:269-270` (lazy `three`/`four` scratch).
- [x] `crates/gambaran-dasar/src/cmyk.rs:459-695` — AVX2 kernels now load/deinterleave/pack directly in `__m256i` registers without `[i32; 8]` stack arrays (bit-for-bit same `_mm256_div_ps` formula).
- [x] `crates/gambaran-dasar/src/raster.rs:266-278,429-460` — row-wise `FlipVertical`/`FlipHorizontal`/`Rotate180` and 8×8 blocked transpose in `transformed` (via `Transform::flags`); row-wise `interleave` plus fast RGB+alpha loop.
- [x] `crates/gambaran-operasi/src/icc.rs:378-395`, `resize.rs:704`, `gambaran-dasar/src/upsample.rs:177-186`, `gambaran-dasar/src/convert.rs:146-168` — added `as_u16_cow` (zero-copy borrow when aligned) and `u16_to_bytes` (single `memcpy` without reallocation).
- [x] `crates/gambaran-operasi/src/filter.rs:510-550` — flat 64×64×64 cache for `quantize` `Matcher` when `coarse == 2 && pixels.len() >= 16_384 && key[3] == 252` (7.988 → 0.521 ms, 15.32x on 1M px microbench).
- [x] `crates/gambaran-dasar/src/pixel.rs:118-137` — vectorizable max scan and 256-entry RGBA LUT with overlapping 4-byte stores in `Palette::expand_interleaved` (2.054 → 0.812 ms, 2.53x on 4M RGB8 px microbench).
- [x] `crates/gambaran-kerangka/src/formats/pfm.rs:226-237` — `extend_from_slice` row copy on native-endian PFM (17.750 → 4.542 ms, 3.91x on 4000×3000 f32 LE microbench).
- [~] `crates/gambaran-kerangka/src/formats/planar.rs:837` — skipped 16-bit `packed_to_planar` change (microbenched slower: 1.914 → 3.527 ms, 0.54x on 4M RGBA16 px).
- [x] `crates/gambaran-operasi/src/ops.rs:260-262` — `flatten` now processes 4096-pixel chunks with reused `Vec<f32>` buffers instead of loading the entire image (12.784 → 8.483 ms, 1.51x on 4M RGBA8 px microbench; 4x lower peak memory).
- [x] `crates/gambaran-operasi/src/convert.rs:141-170` — `store_into` uses `f32` quantization for integer depths up to 24 bits (exact for `<= 2^24`; `u8` 4.520 → 1.178 ms, 3.84x; `u16` 4.706 → 1.213 ms, 3.88x on 12M samples).
- [x] `crates/gambaran-kerangka/src/animation/apng.rs:548-560,590-645` — `remember_canvas_for` saves only the `DisposeOp::Previous` rectangle tightly packed, and `mix` slices each row once and copies whole rows when not blending (5.968 → 1.596 ms, 3.74x on 4000×3000 RGBA8).
- [x] `crates/gambaran-kerangka/src/formats/pnm.rs:600,657` — byte-wise `as_chunks_mut::<8>` P4 unpack (6.289 → 0.493 ms, 12.76x on 4000×3000 PBM) and initial `HEAD_WINDOW` lowered from 64 KB to 4 KB (still grows dynamically to 1 MB).
- [x] `crates/gambaran-kerangka/src/formats/bmp.rs:638,1044` — `HEAD_WINDOW` lowered from 64 KB to 4 KB (max valid header + 256-entry palette is 1,162 bytes) and `const` 5-5-5 `Bitfield`s for `ImageType::Rgb16`.
- [x] `crates/gambaran-kerangka/src/formats/coded.rs:190` — preallocated `Vec::with_capacity` + row-wise `extend_from_slice` in `cut` (8.383 → 0.152 ms, 55.15x on 4000×3000 YUV420 crop).
- [x] `crates/gambaran-kerangka/src/formats/exr.rs:274` — `read_header_prefix` reads directly into `data` via `resize` instead of allocating a second chunk buffer and copying.
- [x] `crates/gambaran-kerangka/src/formats/jp2.rs:971` — `decode_sycc_rgb` preslices planes and hoists `1.0 / normalizer` (9.689 → 9.029 ms, 1.07x on 4M px).
- [~] remaining small items checked and intentionally skipped: `pfm.rs:270`/`jls.rs:120-135` (`InputReader::File` is already `BufReader<File>`, so 1-byte reads are not syscalls), `animation/gif.rs:253` (`presentation(0)` can compose delay-0 sub-frames), `tiff/lab.rs:89` (4096-entry linear LUT measured 2.77x faster but introduced 1 LSB `u8` / 2 LSB `u16` error vs exact `powf`), `dds.rs:1686,1844` (avoiding `vec![0u8; ..]` requires uninit `&mut [u8]` / `unsafe MaybeUninit`).

## python bindings (`gambaran-python`)

- [x] `crates/gambaran-python/src/lib.rs:765` and `crates/gambaran-dasar/src/decoder.rs:160` — `Source::open_reader` returns `ImgSeqError::Io` directly, removing the redundant `File::open(path)?` in `open()`.
- [x] `crates/gambaran-python/src/profile.rs:354` (`Transform::apply`), `crates/gambaran-python/src/gain.rs:79` (`apply_gain_map`), `crates/gambaran-python/src/lib.rs:493` (`Image::load`), and `crates/gambaran-python/src/edit.rs` — detached Python GIL with `py.detach(...)` across all heavy operations.
- [~] `crates/gambaran-python/src/lib.rs:101-106` — existing documented `shortcut:` relying on allocator alignment for `u16`/`f32` buffers in `__getbuffer__` (left as-is; changing `Raster` to typed samples would touch every crate).
