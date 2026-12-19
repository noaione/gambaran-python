from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"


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


# Raw rows: the header states the length, so the missing tail reads as zeros.
RAW = ["alpha-rgba16.ff", "pnm-p6.ppm", "pnm-p5-16.pgm", "bmp-depth24.bmp", "tga-rgb24.tga"]


@pytest.mark.parametrize("name", RAW)
def test_truncated_raw(name: str, tmp_path: Path):
    data = (FIXTURES / name).read_bytes()
    # A path, as a targa has no signature to be told by.
    whole_path = tmp_path / name
    cut_path = tmp_path / f"cut-{name}"
    whole_path.write_bytes(data)
    cut_path.write_bytes(data[: len(data) * 2 // 3])
    whole = np.asarray(gambaran.open(whole_path))
    with pytest.raises(gambaran.DecodeError):
        np.asarray(gambaran.open(cut_path))
    out = np.asarray(gambaran.open(cut_path, allow_truncated=True))
    assert out.shape == whole.shape
    # Rows are stored top-down or bottom-up, so what survived is a prefix or a suffix.
    kept = (out != 0).any(axis=tuple(range(1, out.ndim)))
    assert kept.any() and not kept.all()
    # Every row but the one the cut fell in is the file's own.
    same = (out == whole).all(axis=tuple(range(1, out.ndim)))
    assert same[kept].sum() >= kept.sum() - 1
    assert (~same[kept]).sum() <= 1
