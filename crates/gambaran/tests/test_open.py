from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"

# Fixtures the suite keeps precisely because they cannot be read, plus the
# HEIC kinds hpvcd does not handle and files that are not images.
REFUSED = {
    "alpha-jp2-grayalpha-unlabelled.jp2",
    "animation-elst-skip.avif",
    "animation.heic",
    "avif-broken-alpha.avif",
    "avif-no-picture.avif",
    "dib-not-a-dib.dib",
    "heic-av1.heic",
    "heic-yuv400p14.heic",
    "heic-yuv400p16.heic",
    "heic-yuv420p14.heic",
    "heic-yuv420p16.heic",
    "heic-yuv422p14.heic",
    "heic-yuv422p16.heic",
    "heic-yuv444p14.heic",
    "heic-yuv444p16.heic",
    "icc-srgb.icc",
    "lossy-planes.bin",
    "lossy-rgb.bin",
    "pnm-ascii-comment.pgm",
    "tiff-gray1-pred.tiff",
    "tiff-graya-noalpha.tiff",
    "tiff-palette-3bit.tiff",
    "tiff-webp-unknown.tiff",
    "tiff-ycbcr-16bit.tiff",
    "tiff-ycbcr-lzw.tiff",
    "yuv420p12.y4m",
    "yuv422p12.y4m",
}


@pytest.mark.parametrize("path", sorted(FIXTURES.iterdir()), ids=lambda path: path.name)
def test_every_fixture_decodes_as_its_header_says(path: Path):
    if path.name in REFUSED:
        with pytest.raises(gambaran.DecodeError):
            gambaran.open(path).load()
        return
    # load() first: NumPy swallows an exception raised from the buffer export.
    image = gambaran.open(path).load()
    pixels = np.asarray(image)
    shape = (image.height, image.width) + ((image.channels,) if image.channels > 1 else ())
    assert pixels.shape == shape
    assert not pixels.flags.writeable
    assert pixels.tobytes() == image.tobytes()


def test_bytes_and_paths_give_the_same_pixels():
    path = FIXTURES / "avif-yuv420p.avif"
    assert gambaran.open(path.read_bytes()).tobytes() == gambaran.open(path).tobytes()


def test_high_bit_depth_is_16_bit_with_the_value_low():
    image = gambaran.open(FIXTURES / "heic-yuv420p12.heic")
    pixels = np.asarray(image)
    assert (image.mode, image.bit_depth, pixels.dtype) == ("RGB", 12, np.uint16)
    assert 255 < pixels.max() < 4096


def test_animation_frames():
    image = gambaran.open(FIXTURES / "animation.avif")
    assert image.is_animated
    assert image.mode == "RGBA"
    durations = [image.frame(index).duration for index in range(image.n_frames)]
    assert durations == pytest.approx([0.08, 0.17, 0.11, 0.24])
    last = image.frame(image.n_frames - 1).tobytes()
    assert last != image.tobytes()
    # reading backwards restarts the decoder and gives the same pixels
    assert image.frame(0).tobytes() == image.tobytes()
    with pytest.raises(IndexError):
        image.frame(image.n_frames)


def test_orientation_can_be_left_alone():
    path = FIXTURES / "orientation-heic-rot-90.heic"
    assert gambaran.open(path).size == (3, 4)
    assert gambaran.open(path, apply_orientation=False).size == (4, 3)


def test_errors():
    with pytest.raises(OSError):
        gambaran.open(FIXTURES / "does-not-exist.png")
    with pytest.raises(gambaran.DecodeError):
        gambaran.open(b"not an image at all")
    with pytest.raises(TypeError):
        gambaran.open(1)  # type: ignore[arg-type]
