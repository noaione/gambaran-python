"""Convolution and blurs, checked against NumPy and Pillow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image, ImageFilter

import gambaran

if TYPE_CHECKING:
    from collections.abc import Callable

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


def kernel_size(sigma: float) -> int:
    """The window libblur picks for a sigma (OpenCV's rule, widened)."""
    size = int(max(((sigma - 0.8) / 0.3 + 1) * 2 + 1, 3))
    return size + 1 if size % 2 == 0 else size


def gaussian(array: np.ndarray, sigma: float) -> np.ndarray:
    """A separable Gaussian with the edge pixel repeated, on float samples."""
    size = kernel_size(sigma)
    at = np.arange(size) - size // 2
    weights = np.exp(-0.5 * (at / sigma) ** 2)
    weights /= weights.sum()
    return correlate(correlate(array, weights[None, :]), weights[:, None])


def weigh(array: np.ndarray, top: float, divide: bool = False) -> np.ndarray:
    """Colour times alpha, or divided by it where there is any."""
    alpha = array[..., -1:] / top
    with np.errstate(divide="ignore", invalid="ignore"):
        colour = np.where(alpha > 0, array[..., :-1] / alpha, 0) if divide else array[..., :-1] * alpha
    return np.concatenate([colour, array[..., -1:]], axis=-1)


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.5, 6.0])
@pytest.mark.parametrize("shape", [(23, 31), (23, 31, 2), (23, 31, 3), (23, 31, 4)])
def test_gaussian_blur_matches_the_sum(shape: tuple[int, ...], sigma: float):
    array = noise(*shape)
    got = np.asarray(gambaran.from_array(array).blur(sigma))
    if len(shape) == 3 and shape[2] % 2 == 0:
        expected = weigh(gaussian(weigh(array.astype(np.float64), 255), sigma), 255, divide=True)
    else:
        expected = gaussian(array, sigma)
    assert np.abs(got - rounded(expected, 255)).max() <= 1


@pytest.mark.parametrize(("dtype", "top"), [(np.uint16, 65535), (np.float32, 1.0)])
def test_gaussian_blur_of_deep_images(dtype: type, top: float):
    array = noise(19, 17, 4, dtype=dtype, top=65536) if dtype == np.uint16 else noise(19, 17, 4) / np.float32(255)
    got = np.asarray(gambaran.from_array(array.astype(dtype)).blur(1.5))
    expected = weigh(gaussian(weigh(array.astype(np.float64), top), 1.5), top, divide=True)
    np.testing.assert_allclose(
        got, rounded(expected, top) if dtype == np.uint16 else expected, atol=1 if dtype == np.uint16 else 1e-3
    )


def test_blur_does_not_bleed_colour_from_clear_pixels():
    rgba = np.zeros((9, 9, 4), np.uint8)
    rgba[:, :4] = (200, 30, 30, 255)
    rgba[:, 4:] = (0, 255, 0, 0)
    for method in ("gaussian", "box", "stack"):
        out = np.asarray(gambaran.from_array(rgba).blur(2, method))
        seen = out[..., 3] > 0
        assert seen.any()
        assert np.abs(out[seen][:, :3].astype(int) - (200, 30, 30)).max() <= 2, method


def test_box_blur_is_the_mean_of_the_window():
    array = noise(21, 25, 3)
    got = np.asarray(gambaran.from_array(array).blur(2, "box"))
    expected = rounded(correlate(array, np.full((5, 5), 1 / 25)), 255)
    inside = (slice(2, -2), slice(2, -2))
    assert np.abs(got[inside] - expected[inside]).max() <= 1


@pytest.mark.parametrize("method", ["gaussian", "box", "stack"])
def test_blur_keeps_flat_pictures_flat_and_nothing_at_zero(method: str):
    flat = np.full((16, 20, 3), 77, np.uint8)
    image = gambaran.from_array(flat)
    np.testing.assert_array_equal(np.asarray(image.blur(3, method)), flat)  # pyrefly: ignore[bad-argument-type]
    array = noise(7, 9, 3)
    np.testing.assert_array_equal(np.asarray(gambaran.from_array(array).blur(0, method)), array)  # pyrefly: ignore[bad-argument-type]


def test_stack_blur_is_close_to_a_gaussian():
    smooth = np.clip(np.cumsum(np.cumsum(np.random.default_rng(2).normal(0, 3, (80, 100)), 0), 1) % 256, 0, 255)
    image = gambaran.from_array(smooth.astype(np.uint8))
    exact = np.asarray(image.blur(3)).astype(int)
    stack = np.asarray(image.blur(6, "stack")).astype(int)
    assert np.abs(exact - stack)[10:-10, 10:-10].mean() < 2


def test_blur_keeps_what_the_image_has():
    image = gambaran.from_array(noise(8, 9, 3), profile="display-p3")
    made = image.blur(1)
    assert (made.mode, made.size) == ("RGB", image.size)
    assert made.profile is not None


@pytest.mark.parametrize("method", ["gaussian", "box", "stack"])
def test_blur_gives_the_same_with_any_thread_count(method: str):
    array = noise(60, 70, 4)
    one = np.asarray(gambaran.from_array(array, threads=1).blur(3, method))  # pyrefly: ignore[bad-argument-type]
    many = np.asarray(gambaran.from_array(array, threads=4).blur(3, method))  # pyrefly: ignore[bad-argument-type]
    np.testing.assert_array_equal(one, many)


@pytest.mark.parametrize("radius", [-1, float("nan"), float("inf"), 1001])
def test_blur_refuses_bad_radii(radius: float):
    with pytest.raises(ValueError, match="radius"):
        gambaran.from_array(noise(5, 5)).blur(radius)


def test_blur_refuses_unknown_methods():
    with pytest.raises(ValueError, match="method"):
        gambaran.from_array(noise(5, 5)).blur(1, "tent")  # pyrefly: ignore[bad-argument-type]


def windows(array: np.ndarray, size: int, reduce: Callable[..., np.ndarray]) -> np.ndarray:
    """The reduction over every `size` x `size` window, the edge pixel repeated."""
    flat = array.reshape(*array.shape[:2], -1)
    margin = size // 2
    padded = np.pad(flat, ((margin, margin), (margin, margin), (0, 0)), mode="edge")
    stack = [padded[y : y + flat.shape[0], x : x + flat.shape[1]] for y in range(size) for x in range(size)]
    return reduce(np.stack(stack), axis=0).reshape(array.shape)


@pytest.mark.parametrize("size", [1, 3, 5, 9])
@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 2), (17, 23, 3), (17, 23, 4)])
@pytest.mark.parametrize(("name", "reduce"), [("min_filter", np.min), ("max_filter", np.max)])
def test_min_and_max_filters_match_numpy(
    shape: tuple[int, ...], size: int, name: str, reduce: Callable[..., np.ndarray]
):
    array = noise(*shape)
    got = np.asarray(getattr(gambaran.from_array(array), name)(size))
    np.testing.assert_array_equal(got, windows(array, size, reduce))


@pytest.mark.parametrize(("name", "reduce"), [("min_filter", np.min), ("max_filter", np.max)])
@pytest.mark.parametrize(("dtype", "top"), [(np.uint16, 65536), (np.float32, 1)])
def test_min_and_max_filters_of_deep_images(name: str, reduce: Callable[..., np.ndarray], dtype: type, top: int):
    array = (noise(15, 19, 3, dtype=np.uint16, top=65536) / (65535 if dtype == np.float32 else 1)).astype(dtype)
    got = np.asarray(getattr(gambaran.from_array(array), name)(5))
    np.testing.assert_array_equal(got, windows(array, 5, reduce))


@pytest.mark.parametrize(
    ("name", "pillow"), [("min_filter", ImageFilter.MinFilter), ("max_filter", ImageFilter.MaxFilter)]
)
def test_min_and_max_filters_match_pillow(name: str, pillow: Callable[[int], ImageFilter.Filter]):
    array = noise(21, 29, 3)
    expected = np.asarray(Image.fromarray(array).filter(pillow(5)))
    got = np.asarray(getattr(gambaran.from_array(array), name)(5))
    # Pillow leaves the outer rows and columns as they were; inside they agree.
    np.testing.assert_array_equal(got[2:-2, 2:-2], expected[2:-2, 2:-2])


def test_min_and_max_filters_are_the_same_with_any_thread_count():
    array = noise(70, 50, 3)
    for name in ("min_filter", "max_filter"):
        one = np.asarray(getattr(gambaran.from_array(array, threads=1), name)(7))
        many = np.asarray(getattr(gambaran.from_array(array, threads=4), name)(7))
        np.testing.assert_array_equal(one, many)


@pytest.mark.parametrize("size", [0, 2, 4, 257, -1])
def test_min_and_max_filters_refuse_bad_sizes(size: int):
    for name in ("min_filter", "max_filter"):
        with pytest.raises((ValueError, OverflowError), match=r"size|negative|unsigned|overflow"):
            getattr(gambaran.from_array(noise(5, 5)), name)(size)
