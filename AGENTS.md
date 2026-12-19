# agents

## project

`gambaran` is a Pillow-like (or vips-like) image library for Python, built to be
fast. it opens, decodes, converts, resizes and applies ICC profiles.

- `crates/gambaran-dasar`: core types, pixel layouts, plane writers, colour
  conversion (`convert.rs`), the interleaved `Raster` (`raster.rs`) and, behind
  the `python` feature, what other extension modules need (`python.rs`).
- `crates/gambaran-kerangka`: one module per format in `src/formats/`, animations
  in `src/animation/`.
- `crates/gambaran-operasi`: image operations on decoded layouts and rasters.
  conversions, resizing and colour management are in `src/convert.rs`,
  `resize.rs` and `icc.rs`; filtering and editing in `filter.rs`, `ops.rs` and
  `kernels.rs`; HDR in `tone.rs`; fixed-point resampling in `fixed.rs`.
- `crates/gambaran`: the Rust image API. lazy decoding and metadata in
  `image.rs`; profiles and transforms in `profile.rs`; gain maps in `gain.rs`;
  editing operations in `edit.rs`.
- `crates/gambaran-python`: the pyo3 bindings. Python sources in
  `src-maturin/gambaran`, tests in `tests/`.
- `tools`: the pinned `dav1d` for wheels and Windows (`vcpkg.json`).
- `tests/fixtures`: sample files shared by the Rust and Python suites. the crates
  came from `vs-imageseqs`, whose `tests/make-*-fixtures.py` generated them.

`docs/implementation.md` is what is left to build and why.

python 3.12 or newer, stable-ABI (`abi3-py312`) plus `abi3t-py315`.

## rules

- **commit as you go, never push.** one topic per commit.
- **no conventional commits.** the subject is `stuff: changed thing` or
  `stuff/specific: changed thing`, lowercase words. no body unless the change
  needs an explanation.
- **no co-author.**
- **format with the project tools.** `cargo fmt --all`, `cargo clippy
  --all-targets --all-features -- -D warnings`, `ruff check`, `ruff format` and
  `pyrefly`, installed into `.venv` at the repository root.
- **licences.** this project is MPL-2.0. after changing dependencies, run
  `python3 scripts/collect_licenses.py`; CI fails when its output is stale.

## testing

```console
cargo test
cd crates/gambaran-python && ../../.venv/bin/maturin develop && ../../.venv/bin/python -m pytest -q
```

## releasing

set the version in `Cargo.toml`, rename `[Unreleased]` in `CHANGELOG.md` to
`[x.y.z] - date`, and push a `vx.y.z` tag. running `release.yml` by hand builds
and tests the wheels without publishing.

## pitfalls

- pictures stay in their file's layout (YUV, CMYK, palette) up to Python.
  `Picture::native` keeps it; `Image.convert()` (`gambaran-operasi/src/convert.rs`) is
  the only thing that changes it.
- native planes are upsampled to 4:4:4 only for odd sizes (`Picture::native`).
  `yuv_to_rgb` always upsamples. both use spline36 (`upsample.rs`); readers don't.
- what the probe states (size, format, alpha) must be what the decode produces.
- moxcms has no black point compensation, joins neither two presses nor CMYK
  and gray, hands out XYZ from `new_lab`, and samples XYZ sources onto a coarse
  grid. `icc.rs` works around each; compare with LittleCMS before changing it.
- whether float values are linear follows the file, not the current depth.
- moxcms rewrites lookup-table profiles wrongly: `Profile` never re-encodes one.
- moxcms's `update_rgb_colorimetry_from_cicp` returns false when it worked.
- every pic-scale kernel is exposed, except that `area` is our own: neither
  pic-scale's `box` nor its `area` is an exact area average.
- metadata belongs to `prasasti-gambar` and levels and posterize to
  `genga-python`: don't add them here.
- only `gainforge`'s curves are used, on linear light; see
  `docs/implementation.md` before changing `tone.rs`.
- the `tiff` crate reads a reversed bit order as wrong pixels, fails on LZW
  tiles and panics on planar ones. `formats/tiff_plain.rs` unpacks such pages.
- do not set `panic = "abort"`: young decoders (`hpvcd`) have to be able to
  unwind into a Python exception.
- `hpvcd` does not apply the clean aperture or orientation on its planar path;
  `formats/heif.rs` does the first and the caller's transform the second.
- the sandbox may block uv's default cache. set `UV_CACHE_DIR` inside the
  workspace when a command fails on cache permissions.
- writing style: lowercase headings, direct sentences, comments explain why.
