from io import BytesIO
from typing import Any

import numpy as np
import pytest
from PIL import Image

import gambaran

FORMATS: list[tuple[str, dict[str, Any]]] = [
    ("jpeg", {"quality": 95}),
    ("jpeg", {"quality": 95, "progressive": True}),
    ("webp", {"quality": 95}),
    ("webp", {"lossless": True}),
    ("jpeg2000", {}),
]


def page(width: int, height: int, mode: str) -> Image.Image:
    # Smooth, so that how a codec scales hardly matters.
    y, x = np.mgrid[0:height, 0:width]
    ramp = (x * 255 // width).astype(np.uint8)
    down = (y * 255 // height).astype(np.uint8)
    return Image.fromarray(np.dstack([ramp, down, 255 - ramp])).convert(mode)


@pytest.mark.parametrize(("fmt", "options"), FORMATS)
@pytest.mark.parametrize("size", [(1600, 1200), (1601, 1203)])
def test_reduced_thumbnails_match_the_full_decode(fmt: str, options: dict[str, Any], size: tuple[int, int]):
    data = BytesIO()
    page(*size, "RGB").save(data, fmt, **options)
    for wanted in [(100, 100), (300, 300), (700, 700)]:
        quick = gambaran.open(data.getvalue()).thumbnail(wanted)
        full = gambaran.open(data.getvalue())
        np.asarray(full.convert("RGB"))
        slow = full.thumbnail(wanted)
        assert (quick.size, quick.mode) == (slow.size, slow.mode)
        difference = np.abs(np.asarray(quick).astype(int) - np.asarray(slow))
        assert difference.mean() < 2, (wanted, difference.mean())


@pytest.mark.parametrize("fmt", ["jpeg", "webp"])
def test_reduced_thumbnails_are_upright(fmt: str):
    exif = Image.Exif()
    exif[0x0112] = 6
    data = BytesIO()
    page(1600, 800, "RGB").save(data, fmt, exif=exif, quality=95)
    out = gambaran.open(data.getvalue()).thumbnail((100, 100))
    assert out.size == (50, 100)
    expected = page(1600, 800, "RGB").rotate(-90, expand=True).resize((50, 100))
    assert np.abs(np.asarray(out).astype(int) - np.asarray(expected)).mean() < 3


@pytest.mark.parametrize("mode", ["L", "CMYK"])
def test_reduced_thumbnails_of_other_modes(mode: str):
    data = BytesIO()
    page(1600, 1200, mode).save(data, "jpeg", quality=95)
    out = gambaran.open(data.getvalue()).thumbnail((100, 100))
    assert (out.size, out.mode) == ((100, 75), "L" if mode == "L" else "RGB")
