"""Convolution and blurs, checked against NumPy and Pillow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image, ImageFilter

import gambaran

if TYPE_CHECKING:
    from gambaran._gambaran import Edge

NUMPY_EDGES: dict[Edge, str] = {
    "clamp": "edge",
    "reflect": "symmetric",
    "reflect101": "reflect",
    "wrap": "wrap",
    "constant": "constant",
}

KERNEL = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], np.float64)


def noise(*shape: int, dtype: type = np.uint8, top: int = 256) -> np.ndarray:
    return np.random.default_rng(len(shape) + shape[0]).integers(0, top, shape).astype(dtype)


def correlate(array: np.ndarray, kernel: np.ndarray, edge: str = "edge") -> np.ndarray:
    """The textbook sum: the kernel laid over each pixel as written, not flipped."""
    flat = array.reshape(*array.shape[:2], -1).astype(np.float64)
    (high, wide), (up, left) = kernel.shape, (kernel.shape[0] // 2, kernel.shape[1] // 2)
    padded = np.pad(flat, ((up, up), (left, left), (0, 0)), mode=edge)  # pyrefly: ignore[no-matching-overload]
    out = np.zeros(flat.shape)
    for y in range(high):
        for x in range(wide):
            out += kernel[y, x] * padded[y : y + flat.shape[0], x : x + flat.shape[1]]
    return out.reshape(array.shape)


def rounded(values: np.ndarray, top: float) -> np.ndarray:
    return np.clip(np.floor(values + 0.5), 0, top)


@pytest.mark.parametrize("edge", NUMPY_EDGES)
@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 2), (17, 23, 3), (17, 23, 4)])
def test_filter_is_a_correlation(shape: tuple[int, ...], edge: Edge):
    array = noise(*shape)
    got = np.asarray(gambaran.from_array(array).filter(KERNEL.tolist(), edge=edge))
    expected = rounded(correlate(array, KERNEL / KERNEL.sum(), NUMPY_EDGES[edge]), 255)
    assert np.abs(got - expected).max() <= 1


@pytest.mark.parametrize(("dtype", "top"), [(np.uint16, 65535), (np.float32, 1.0)])
def test_filter_of_deep_images(dtype: type, top: float):
    array = noise(13, 19, 3, dtype=dtype, top=65536) if dtype == np.uint16 else noise(13, 19, 3) / np.float32(255)
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)
    got = np.asarray(gambaran.from_array(array.astype(dtype)).filter(kernel.tolist(), scale=1, offset=0.25 * top))
    expected = correlate(array, kernel) + 0.25 * top
    expected = rounded(expected, top) if dtype == np.uint16 else expected
    np.testing.assert_allclose(got, expected, atol=1 if dtype == np.uint16 else 1e-4)


def test_filter_scale_and_offset():
    array = noise(9, 9)
    image = gambaran.from_array(array)
    identity = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    np.testing.assert_array_equal(np.asarray(image.filter(identity)), array)
    np.testing.assert_array_equal(np.asarray(image.filter(identity, scale=2)), rounded(array / 2, 255))
    brighter = np.clip(array.astype(int) + 10, 0, 255)
    np.testing.assert_array_equal(np.asarray(image.filter(identity, offset=10)), brighter)
    # a kernel that sums to zero has a scale of one
    edge = np.asarray(image.filter([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]))
    assert edge.dtype == np.uint8
    assert np.asarray(image.filter([[1]], scale=1)).tolist() == array.tolist()


@pytest.mark.parametrize("size", [3, 5])
def test_filter_matches_pillow_with_its_rows_reversed(size: int):
    """Pillow's Kernel reads the rows bottom to top; this one reads them as written."""
    kernel = np.random.default_rng(size).integers(0, 9, (size, size)).astype(np.float64)
    array = noise(21, 29, 3)
    expected = np.asarray(
        Image.fromarray(array).filter(ImageFilter.Kernel((size, size), kernel.flatten().tolist(), scale=kernel.sum()))
    )
    got = np.asarray(gambaran.from_array(array).filter(kernel[::-1].tolist()))
    margin = size // 2
    inside = (slice(margin, -margin), slice(margin, -margin))
    assert np.abs(got[inside].astype(int) - expected[inside]).max() <= 1


def test_filter_keeps_what_the_image_has():
    image = gambaran.from_array(noise(8, 9, 3), profile="display-p3")
    made = image.filter([[1]])
    assert made.mode == "RGB"
    assert made.size == image.size
    assert made.profile is not None


@pytest.mark.parametrize(
    "kernel",
    [[], [[]], [[1, 2]], [[1], [2]], [[1, 2, 3], [4, 5, 6], [7, 8]], [[float("nan")]]],
)
def test_filter_refuses_bad_kernels(kernel: list[list[float]]):
    with pytest.raises(ValueError, match="kernel"):
        gambaran.from_array(noise(5, 5)).filter(kernel)


def test_filter_refuses_bad_scale_and_edge():
    image = gambaran.from_array(noise(5, 5))
    with pytest.raises(ValueError, match="scale"):
        image.filter([[1]], scale=0)
    with pytest.raises(ValueError, match="edge"):
        image.filter([[1]], edge="mirror")  # pyrefly: ignore[bad-argument-type]


def test_filter_uses_every_thread_count():
    array = noise(40, 50, 3)
    kernel = KERNEL.tolist()
    one = np.asarray(gambaran.from_array(array, threads=1).filter(kernel))
    many = np.asarray(gambaran.from_array(array, threads=4).filter(kernel))
    np.testing.assert_array_equal(one, many)
