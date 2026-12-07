import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import gambaran

PAGES = Path(__file__).parents[3] / "tests" / "fixtures" / "tiff-pages.tiff"


def test_every_page_is_read_as_it_is_stored():
    image = gambaran.open(PAGES)
    assert image.n_frames == 3
    assert not image.is_animated
    with Image.open(PAGES) as reference:
        for index in range(3):
            reference.seek(index)
            page = image.frame(index)
            assert (page.mode, page.size) == (reference.mode, reference.size)
            assert page.n_frames == 3
            assert page.duration is None
            np.testing.assert_array_equal(np.asarray(page), np.asarray(reference))
    # A page leads back to any other.
    assert image.frame(2).frame(0).size == image.size


def test_pages_from_memory_and_out_of_range():
    image = gambaran.open(PAGES.read_bytes())
    assert image.frame(1).size == (5, 7)
    with pytest.raises(IndexError):
        image.frame(3)


def test_the_pixel_limit_holds_for_later_pages():
    data = io.BytesIO()
    Image.new("L", (4, 4)).save(data, "TIFF", save_all=True, append_images=[Image.new("L", (40, 40))])
    image = gambaran.open(data.getvalue(), max_pixels=100)
    with pytest.raises(gambaran.DecodeError, match="max_pixels"):
        image.frame(1)


def test_one_page_stays_a_still():
    image = gambaran.open(PAGES.parent / "tiff-rgb8.tiff")
    assert image.n_frames == 1
    assert image.frame(0).size == image.size


def test_heic_sequence():
    image = gambaran.open(PAGES.parent / "animation.heic")
    assert (image.n_frames, image.is_animated, image.mode) == (4, True, "RGBA")
    frames = [image.frame(index) for index in range(4)]
    assert [frame.duration for frame in frames] == [0.15] * 4
    first = np.asarray(frames[0]).copy()
    assert not np.array_equal(first, np.asarray(frames[3]))
    # Going back starts the decoder again.
    np.testing.assert_array_equal(np.asarray(image.frame(0)), first)


def test_heic_frames_come_in_the_order_they_are_shown():
    # Twelve frames with B pictures: a square moves right six pixels a frame,
    # and the transparent band widens by eight.
    image = gambaran.open(PAGES.parent / "animation-bframes.heic")
    assert (image.n_frames, image.mode, image.size) == (12, "YUVA", (96, 64))
    for index in [*range(12), 4]:
        frame = image.frame(index)
        assert frame.duration == pytest.approx(0.1)
        rgba = np.asarray(frame.convert("RGBA")).astype(int)
        yellow = np.flatnonzero((rgba[20, :, 0] > 180) & (rgba[20, :, 2] < 100))
        assert abs(yellow[0] - (4 + 6 * index)) <= 1
        assert (rgba[0, :, 3] < 180).sum() == min(8 * index, 96)


def test_a_damaged_heic_sequence_is_refused():
    data = bytearray((PAGES.parent / "animation-bframes.heic").read_bytes())
    # The last box holds the samples.
    start = data.rindex(b"mdat") + 4
    data[start:] = bytes(len(data) - start)
    image = gambaran.open(bytes(data))
    with pytest.raises(gambaran.DecodeError):
        for index in range(image.n_frames):
            image.frame(index).load()


@pytest.mark.parametrize("name", ["lzw", "predictor", "packbits", "tiled", "pages"])
def test_compressed_and_tiled_palettes(name: str):
    path = PAGES.parent / f"tiff-palette-{name}.tiff"
    image = gambaran.open(path)
    with Image.open(path) as reference:
        # Later pages first, which walks to them rather than starting there.
        for index in reversed(range(image.n_frames)):
            reference.seek(index)
            page = image.frame(index)
            assert page.mode == "P"
            np.testing.assert_array_equal(np.asarray(page.convert("RGB")), np.asarray(reference.convert("RGB")))
