from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import gambaran


def noise(width: int, height: int, mode: str) -> Image.Image:
    shape = (height, width, 3)
    array = np.random.default_rng(1).integers(0, 256, shape, np.uint8)
    return Image.fromarray(array).convert(mode)


def png(image: Image.Image) -> bytes:
    data = BytesIO()
    image.save(data, "png")
    return data.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "L", "P"])
def test_truncated_png(mode: str):
    original = noise(300, 400, mode)
    data = png(original)
    cut = data[: len(data) // 2]
    with pytest.raises(gambaran.DecodeError):
        np.asarray(gambaran.open(cut))
    image = gambaran.open(cut, allow_truncated=True)
    out = np.asarray(image)
    assert out.shape == np.asarray(original).shape
    # Roughly the first half survives, and what was never read is zero.
    np.testing.assert_array_equal(out[:150], np.asarray(original)[:150])
    assert not out[-100:].any()


def test_max_pixels():
    data = png(noise(30, 40, "RGB"))
    assert gambaran.open(data, max_pixels=1200).size == (30, 40)
    with pytest.raises(gambaran.DecodeError, match="max_pixels"):
        gambaran.open(data, max_pixels=1199)
