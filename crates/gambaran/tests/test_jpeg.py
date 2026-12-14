"""Lossless JPEG, which zune-jpeg decodes at eight bits."""

from pathlib import Path

import numpy as np
import pytest

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"


def test_lossless_rgb_keeps_every_sample():
    image = gambaran.open(FIXTURES / "lossless-rgb.jpg")
    assert (image.mode, image.bit_depth) == ("RGB", 8)
    values = np.asarray(image)
    expected = np.array(
        [[[(x * 31) % 256, (y * 41) % 256, ((x + y) * 17) % 256] for x in range(8)] for y in range(6)],
        np.uint8,
    )
    np.testing.assert_array_equal(values, expected)


def test_lossless_gray_keeps_every_sample():
    image = gambaran.open(FIXTURES / "lossless-gray.jpg")
    assert (image.mode, image.bit_depth) == ("L", 8)
    values = np.asarray(image)
    expected = np.array([[(x * 19 + y * 23) % 256 for x in range(8)] for y in range(6)], np.uint8)
    np.testing.assert_array_equal(values, expected)


def test_lossless_twelve_bit_is_not_decoded():
    with pytest.raises(gambaran.DecodeError, match="8-bit"):
        gambaran.open(FIXTURES / "lossless-gray12.jpg").load()
