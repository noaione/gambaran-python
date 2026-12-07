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
