"""Pages the `tiff` crate cannot read as they stand.

Each is a lossless rewrite, by `tiffcp`, of a plain file kept beside it.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"


def samples(name: str, page: int = 0):
    image = gambaran.open(FIXTURES / f"tiff-plain-{name}.tiff").frame(page)
    return np.asarray(image)


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("gray-reversed", "gray"),
        ("gray-tiled-lzw", "gray"),
        ("gray-zstd", "gray"),
        ("rgb-tiled-lzma", "rgb"),
        ("rgb-planar-tiles", "rgb"),
        ("float-planar-tiles", "float"),
        ("bilevel-rle", "bilevel"),
        ("bilevel-g3", "bilevel"),
        ("bilevel-g3-2d", "bilevel"),
        ("bilevel-g4-reversed", "bilevel"),
    ],
)
def test_rewritten_pages_match_their_source(name: str, source: str):
    got, want = samples(name), samples(source)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_a_later_page_is_rewritten_too():
    assert gambaran.open(FIXTURES / "tiff-plain-gray-pages.tiff").n_frames == 2
    for page in (0, 1):
        np.testing.assert_array_equal(samples("gray-pages", page), samples("gray"))


def test_tiled_and_compressed_ycbcr():
    tiled = gambaran.open(FIXTURES / "tiff-plain-ycbcr-tiled.tiff")
    plain = gambaran.open(FIXTURES / "tiff-ycbcr-420.tiff")
    for got, want in zip(tiled.planes, plain.planes, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("name", ["gray-tiled-lzw", "gray-zstd", "bilevel-g3"])
def test_a_damaged_page_is_refused(name: str):
    data = (FIXTURES / f"tiff-plain-{name}.tiff").read_bytes()
    # Zeroes the chunks and leaves the header and the directory at the end.
    directory = int.from_bytes(data[4:8], "little")
    broken = data[:8] + bytes(directory - 8) + data[directory:]
    with pytest.raises(gambaran.DecodeError):
        gambaran.open(broken).load()


def test_a_zstandard_page():
    # Written to stand for a compression nothing read.
    image = gambaran.open(FIXTURES / "tiff-webp-unknown.tiff")
    assert np.asarray(image)[0, 0].tolist() == [10, 20, 30]


@pytest.mark.parametrize("name", ["associated", "unassociated"])
def test_alpha_comes_out_straight(name: str):
    path = FIXTURES / f"tiff-alpha-{name}.tiff"
    got = np.asarray(gambaran.open(path)).astype(int)
    want = np.asarray(Image.open(path)).astype(int)
    assert np.abs(got - want).max() <= 1


def test_half_floats_are_widened():
    image = gambaran.open(FIXTURES / "tiff-half.tiff")
    assert (image.mode, image.bit_depth) == ("RGB", 32)
    full = np.asarray(gambaran.open(FIXTURES / "tiff-plain-float.tiff"))
    np.testing.assert_allclose(np.asarray(image), full, atol=1e-3)


def test_signed_samples_open_as_a_signed_gray_mode():
    image = gambaran.open(FIXTURES / "tiff-signed.tiff")
    assert (image.mode, image.bit_depth) == ("I;16S", 16)
    values = np.asarray(image)
    assert values.dtype == np.int16
    assert values.shape == (image.height, image.width)


@pytest.mark.parametrize(
    ("name", "mode", "dtype", "first"),
    [
        ("tiff-signed16-neg.tiff", "I;16S", np.int16, [-1000, -700, -400, -100, 200, 500, 800, 1100]),
        (
            "tiff-gray32.tiff",
            "I;32",
            np.uint32,
            [0, 500_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000, 2_500_000_000, 3_000_000_000, 3_500_000_000],
        ),
        (
            "tiff-gray32s.tiff",
            "I;32S",
            np.int32,
            [-1_000_000_000, -800_000_000, -600_000_000, -400_000_000, -200_000_000, 0, 200_000_000, 400_000_000],
        ),
    ],
)
def test_integer_sample_pages(name: str, mode: str, dtype: type, first: list[int]):
    image = gambaran.open(FIXTURES / name)
    assert (image.mode, image.bit_depth) == (mode, np.dtype(dtype).itemsize * 8)
    values = np.asarray(image)
    assert values.dtype == dtype
    assert values[0].tolist() == first


@pytest.mark.parametrize(
    ("name", "depth", "top"), [("tiff-gray1.tiff", 1, 1), ("tiff-gray2.tiff", 2, 3), ("tiff-gray4.tiff", 4, 15)]
)
def test_narrow_gray_keeps_its_depth(name: str, depth: int, top: int):
    image = gambaran.open(FIXTURES / name)
    assert (image.mode, image.bit_depth, image.is_float) == ("L", depth, False)
    values = np.asarray(image)
    assert values.dtype == np.uint8
    assert values.max() == top


def test_three_bit_palette_is_read_as_indices():
    image = gambaran.open(FIXTURES / "tiff-palette-3bit.tiff")
    assert (image.mode, image.bit_depth) == ("P", 8)
    assert image.palette is not None
    assert np.asarray(image.palette).shape == (8, 3)
    np.testing.assert_array_equal(np.asarray(image.palette)[0], [0, 62, 125])
    np.testing.assert_array_equal(np.asarray(image), np.zeros((2, 4), np.uint8))


def test_gray_alpha_half_floats_are_widened_exactly():
    image = gambaran.open(FIXTURES / "tiff-graya-half.tiff")
    assert (image.mode, image.bit_depth, image.is_float) == ("LA", 32, True)
    values = np.asarray(image)
    assert values.dtype == np.float32
    np.testing.assert_allclose(values[1, 0], [-0.25, 0.25])
    np.testing.assert_allclose(values[0, 3], [2.0, 0.5])


def test_unsigned_32_bit_rgb_keeps_its_samples():
    image = gambaran.open(FIXTURES / "tiff-rgb32.tiff")
    assert (image.mode, image.bit_depth, image.is_float) == ("RGB", 32, False)
    values = np.asarray(image)
    assert values.dtype == np.uint32
    assert values[0].tolist() == [
        [0, 0, 0],
        [100_000_000, 200_000_000, 300_000_000],
        [200_000_000, 400_000_000, 600_000_000],
        [300_000_000, 600_000_000, 900_000_000],
    ]
