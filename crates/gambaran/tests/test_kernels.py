"""The resampling kernels pic-scale lacks, against ImageMagick's output."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

import gambaran

if TYPE_CHECKING:
    from gambaran._gambaran import Kernel

ROW = np.array([[10, 200, 30, 250, 60, 90, 140, 20]], np.uint8)

# ImageMagick 7.1.2: `-filter <name> -resize 13x1!` and `5x1!` of ROW.
EXPECTED: dict[Kernel, tuple[list[int], list[int]]] = {
    "sinc": ([0, 121, 198, 62, 61, 230, 231, 32, 30, 161, 147, 52, 2], [72, 146, 129, 99, 78]),
    "sincfast": ([0, 121, 198, 62, 61, 230, 231, 32, 30, 161, 147, 52, 2], [72, 146, 129, 99, 78]),
    "jinc": ([15, 108, 144, 97, 106, 185, 174, 73, 59, 125, 127, 71, 22], [79, 136, 131, 99, 77]),
    "parzen": ([0, 94, 200, 70, 70, 240, 175, 48, 67, 120, 142, 68, 8], [84, 127, 145, 93, 72]),
    "cosine": ([0, 100, 200, 68, 69, 238, 185, 44, 56, 130, 143, 68, 5], [82, 135, 139, 92, 76]),
    "lanczossharp": (
        [0, 97, 206, 66, 66, 244, 181, 43, 61, 126, 145, 67, 5],
        [83, 131, 143, 92, 74],
    ),
    "mks2021": ([0, 92, 200, 65, 65, 241, 176, 48, 68, 119, 142, 65, 8], [85, 125, 145, 93, 72]),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_matches_imagemagick(name: Kernel):
    image = gambaran.from_array(ROW)
    for width, expected in zip((13, 5), EXPECTED[name], strict=True):
        out = np.asarray(image.resize((width, 1), name)).ravel()
        # The last digit is where float rounding differs.
        np.testing.assert_allclose(out, expected, atol=1, err_msg=f"{name} to {width}")


@pytest.mark.parametrize("name", EXPECTED)
@pytest.mark.parametrize("size", [(17, 11), (4, 3)])
def test_flat_stays_flat(name: Kernel, size: tuple[int, int]):
    flat = np.full((9, 12, 3), (200, 100, 30), np.uint8)
    out = np.asarray(gambaran.from_array(flat).resize(size, name))
    assert (out == (200, 100, 30)).all()


@pytest.mark.parametrize("name", ["sinc", "mks2021"])
def test_colour_under_transparency_does_not_bleed(name: Kernel):
    pixels = np.zeros((8, 8, 4), np.uint8)
    pixels[:, :4] = (255, 0, 0, 255)
    pixels[:, 4:, :3] = (0, 255, 0)  # transparent green
    out = np.asarray(gambaran.from_array(pixels, "RGBA").resize((16, 16), name))
    opaque = out[..., 3] > 200
    assert opaque.any()
    assert (out[opaque][:, 1] < 8).all()


@pytest.mark.skipif(shutil.which("magick") is None, reason="ImageMagick is not installed")
@pytest.mark.parametrize("name", EXPECTED)
def test_whole_picture_against_imagemagick(name: Kernel, tmp_path):
    magick = shutil.which("magick")
    assert magick is not None
    filter_name = {"mks2021": "MagicKernelSharp2021"}.get(name, name)
    rng = np.random.default_rng(3)
    rows, columns = np.mgrid[0:61, 0:83]
    wave = np.stack(
        [np.sin(columns / 7) * 60 + 128, np.cos(rows / 5) * 60 + 128, (columns // 9) % 2 * 200 + 20],
        -1,
    )
    picture = np.clip(wave + rng.normal(0, 6, wave.shape), 0, 255).astype(np.uint8)
    source = tmp_path / "in.png"
    Image.fromarray(picture).save(source)
    for size in [(166, 122), (41, 30), (20, 90)]:
        target = tmp_path / "out.png"
        subprocess.run(
            [magick, str(source), "-filter", filter_name, "-resize", "{}x{}!".format(*size), str(target)],
            check=True,
        )
        expected = np.asarray(Image.open(target).convert("RGB")).astype(int)
        out = np.asarray(gambaran.open(source).resize(size, name)).astype(int)
        assert np.abs(out - expected).max() <= 1, f"{name} to {size}"


def test_names_are_still_the_same_set():
    image = gambaran.from_array(ROW)
    with pytest.raises(ValueError, match="unknown kernel"):
        image.resize((4, 1), "no-such-kernel")  # pyrefly: ignore[bad-argument-type]
