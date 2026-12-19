"""Icon containers keep the mode of the payload they select."""

from pathlib import Path

import numpy as np
import pytest

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"


@pytest.mark.parametrize(
    ("name", "mode", "depth", "shape", "first"),
    [
        ("ico-dib24.ico", "RGB", 8, (4, 4, 3), None),
        ("ico-dib8.ico", "RGB", 8, (4, 4, 3), None),
        ("ico-png-rgb.ico", "RGB", 8, (4, 4, 3), [10, 20, 30]),
        ("icns-rgb.icns", "RGB", 8, (16, 16, 3), [40, 50, 60]),
        ("icns-jp2.icns", "RGB", 8, (2, 3, 3), [1, 2, 3]),
        ("ico-png.ico", "RGBA", 8, (32, 32, 4), [1, 0, 255, 64]),
    ],
)
def test_payload_modes_are_kept(name: str, mode: str, depth: int, shape: tuple[int, ...], first: list[int] | None):
    image = gambaran.open(FIXTURES / name)
    assert (image.mode, image.bit_depth) == (mode, depth)
    values = np.asarray(image)
    assert values.shape == shape
    if first is not None:
        assert values[0, 0].tolist() == first
