"""Images made in memory and the operations on them, checked against Pillow and NumPy."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from PIL import Image, ImageFilter

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"


def noise(*shape: int, dtype: type = np.uint8, top: int = 256) -> np.ndarray:
    return np.random.default_rng(len(shape) + shape[0]).integers(0, top, shape).astype(dtype)


def pixels(image: gambaran.Image | gambaran.Plane) -> np.ndarray:
    return np.asarray(image)


def opened(array: np.ndarray, mode: str | None = None, fmt: str = "png", **options) -> gambaran.Image:
    data = BytesIO()
    Image.fromarray(array, mode).save(data, fmt, **options)
    return gambaran.open(data.getvalue())


@pytest.mark.parametrize(("shape", "mode"), [((5, 7), "L"), ((5, 7, 2), "LA"), ((5, 7, 3), "RGB"), ((5, 7, 4), "RGBA")])
@pytest.mark.parametrize(("dtype", "depth"), [(np.uint8, 8), (np.uint16, 16), (np.float32, 32)])
def test_from_array(shape: tuple[int, ...], mode: str, dtype: type, depth: int):
    array = noise(*shape, dtype=dtype)
    image = gambaran.from_array(array)
    expected = ("F" if depth == 32 else "I;16") if mode == "L" and depth > 8 else mode
    assert (image.mode, image.bit_depth, image.size) == (expected, depth, (7, 5))
    np.testing.assert_array_equal(pixels(image), array)
    assert (image.n_frames, image.is_animated, image.exif, image.dpi, image.orientation) == (1, False, None, None, 1)


def test_from_array_takes_strided_views_and_copies():
    array = noise(8, 10, 3)
    view = array[::2, ::-1]
    image = gambaran.from_array(view)
    np.testing.assert_array_equal(pixels(image), view)
    array[:] = 0
    assert pixels(image).any()


def test_from_array_other_modes():
    inks = noise(4, 6, 4)
    assert gambaran.from_array(inks, "CMYK").mode == "CMYK"
    deep = gambaran.from_array(noise(4, 6, dtype=np.uint16, top=1024), bit_depth=10)
    assert deep.bit_depth == 10
    palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    indices = noise(4, 6, top=3)
    image = gambaran.from_array(indices, "P", palette=palette)
    assert image.mode == "P"
    np.testing.assert_array_equal(pixels(image), indices)
    assert image.palette is not None
    np.testing.assert_array_equal(np.asarray(image.palette), palette)
    np.testing.assert_array_equal(pixels(image.convert("RGB")), palette[indices])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"array": noise(4, 4, 3), "mode": "L"}, "channels"),
        ({"array": noise(4)}, "height, width"),
        ({"array": noise(4, 4), "mode": "P"}, "palette"),
        ({"array": noise(4, 4), "mode": "P", "palette": noise(2, 3)}, "every index"),
        ({"array": noise(4, 4, dtype=np.uint16, top=2000), "bit_depth": 10}, "does not fit"),
        ({"array": noise(4, 4, 5)}, "mode"),
        ({"array": noise(4, 4), "profile": "srgb"}, "another kind"),
    ],
)
def test_from_array_refuses(arguments: dict, message: str):
    with pytest.raises(ValueError, match=message):
        gambaran.from_array(**arguments)


def test_from_array_refuses_other_types():
    with pytest.raises(TypeError, match="uint8"):
        gambaran.from_array(np.zeros((2, 2), np.float64))


def test_new():
    assert pixels(gambaran.new("L", (3, 2), 255)).tolist() == [[255] * 3] * 2
    assert pixels(gambaran.new("RGB", (1, 1), (1, 2, 3))).tolist() == [[[1, 2, 3]]]
    assert pixels(gambaran.new("RGBA", (1, 1))).tolist() == [[[0, 0, 0, 255]]]
    assert pixels(gambaran.new("RGBA", (1, 1), (1, 2, 3, 4))).tolist() == [[[1, 2, 3, 4]]]
    assert gambaran.new("F", (1, 1), 0.5).bit_depth == 32
    assert pixels(gambaran.new("L", (1, 1), 1000, bit_depth=10))[0, 0] == 1000
    with pytest.raises(ValueError, match="colour"):
        gambaran.new("RGB", (1, 1), (1, 2))


@pytest.mark.parametrize("box", [(0, 0, 9, 7), (1, 2, 8, 6), (8, 6, 9, 7)])
def test_crop(box: tuple[int, int, int, int]):
    array = noise(7, 9, 3)
    left, top, right, bottom = box
    np.testing.assert_array_equal(pixels(gambaran.from_array(array).crop(box)), array[top:bottom, left:right])


@pytest.mark.parametrize("box", [(0, 0, 10, 7), (-1, 0, 4, 4), (3, 3, 3, 4)])
def test_crop_stays_inside(box: tuple[int, int, int, int]):
    with pytest.raises(ValueError, match="inside"):
        gambaran.from_array(noise(7, 9)).crop(box)


def test_crop_keeps_yuv_and_palettes():
    image = opened(noise(16, 32, 3), fmt="webp", quality=90)
    assert (image.mode, image.subsampling) == ("YUV", "4:2:0")
    aligned = image.crop((2, 4, 12, 10))
    assert (aligned.subsampling, aligned.size) == ("4:2:0", (10, 6))
    np.testing.assert_array_equal(pixels(aligned.planes[0]), pixels(image.planes[0])[4:10, 2:12])
    np.testing.assert_array_equal(pixels(aligned.planes[1]), pixels(image.planes[1])[2:5, 1:6])
    odd = image.crop((1, 1, 8, 8))
    assert (odd.subsampling, odd.size) == ("4:4:4", (7, 7))
    assert pixels(odd.planes[1]).shape == (7, 7)

    indexed = gambaran.from_array(noise(4, 4, top=2), "P", palette=noise(2, 3))
    assert indexed.crop((0, 0, 2, 2)).mode == "P"


@pytest.mark.parametrize(("angle", "turns"), [(0, 0), (90, -1), (180, 2), (270, 1), (-90, 1)])
def test_rot(angle: int, turns: int):
    array = noise(5, 8, 3)
    np.testing.assert_array_equal(pixels(gambaran.from_array(array).rot(angle)), np.rot90(array, turns))


def test_flip():
    array = noise(5, 8)
    image = gambaran.from_array(array)
    np.testing.assert_array_equal(pixels(image.flip("horizontal")), array[:, ::-1])
    np.testing.assert_array_equal(pixels(image.flip("vertical")), array[::-1])


def test_rot_swaps_yuv_subsampling():
    image = opened(noise(16, 32, 3), fmt="avif", subsampling="4:2:2")
    assert image.subsampling == "4:2:2"
    turned = image.rot(90)
    assert (turned.size, turned.subsampling) == ((16, 32), "4:4:0")
    np.testing.assert_array_equal(pixels(turned.planes[1]), np.rot90(pixels(image.planes[1]), -1))


def test_lut_matches_pillow():
    gray = noise(9, 11)
    table = [255 - value for value in range(256)]
    expected = np.asarray(Image.fromarray(gray).point(table))
    np.testing.assert_array_equal(pixels(gambaran.from_array(gray).lut(table)), expected)
    np.testing.assert_array_equal(pixels(gambaran.from_array(gray).lut(np.array(table, np.uint8))), expected)

    rgb = noise(9, 11, 3)
    tables = [*table, *range(256), *[value // 2 for value in range(256)]]
    expected = np.asarray(Image.fromarray(rgb).point(tables))
    image = gambaran.from_array(rgb)
    np.testing.assert_array_equal(pixels(image.lut(tables)), expected)
    woven = np.array(tables, np.uint8).reshape(3, 256).T.copy()
    np.testing.assert_array_equal(pixels(image.lut(woven)), expected)


def test_lut_leaves_alpha_and_changes_depth():
    rgba = noise(4, 4, 4)
    out = gambaran.from_array(rgba).lut(np.zeros(256, np.uint8))
    np.testing.assert_array_equal(pixels(out)[..., 3], rgba[..., 3])
    assert not pixels(out)[..., :3].any()

    wide = gambaran.from_array(rgba).lut(np.arange(256, dtype=np.uint16) * 257)
    assert wide.bit_depth == 16
    np.testing.assert_array_equal(pixels(wide), rgba.astype(np.uint16) * 257)

    light = gambaran.from_array(rgba[..., 0]).lut(np.linspace(0, 1, 256, dtype=np.float32))
    assert light.mode == "F"
    np.testing.assert_allclose(pixels(light), rgba[..., 0] / 255, atol=1e-6)


def test_lut_refuses():
    with pytest.raises(ValueError, match="256"):
        gambaran.from_array(noise(2, 2)).lut([0] * 100)
    with pytest.raises(ValueError, match="float"):
        gambaran.new("F", (2, 2)).lut([0] * 256)


@pytest.mark.parametrize("shape", [(13, 17), (13, 17, 3), (13, 17, 4)])
def test_histogram_and_extrema_match_pillow(shape: tuple[int, ...]):
    array = noise(*shape, top=200)
    image, reference = gambaran.from_array(array), Image.fromarray(array)
    assert image.histogram() == reference.histogram()
    assert image.extrema() == reference.getextrema()


def test_extrema_of_floats_and_deep_images():
    array = np.array([[-1.5, 0.25], [np.nan, 3.0]], np.float32)
    assert gambaran.from_array(array).extrema() == (-1.5, 3.0)
    deep = gambaran.from_array(noise(8, 8, dtype=np.uint16, top=4096), bit_depth=12)
    assert len(deep.histogram()) == 4096
    assert sum(deep.histogram()) == 64


def test_channel_and_merge():
    array = noise(6, 5, 4)
    image = gambaran.from_array(array)
    for name, index in (("R", 0), ("G", 1), ("B", 2), ("A", 3), (-1, 3), (2, 2)):
        assert image.channel(name).mode == "L"
        np.testing.assert_array_equal(pixels(image.channel(name)), array[..., index])
    merged = gambaran.merge([image.channel(index) for index in range(3)], "RGB")
    np.testing.assert_array_equal(pixels(merged), array[..., :3])
    with pytest.raises(IndexError):
        image.channel("K")
    with pytest.raises(IndexError):
        image.channel(4)
    with pytest.raises(ValueError, match="one size"):
        gambaran.merge([image.channel(0), image.channel(1), gambaran.new("L", (1, 1))], "RGB")


def test_flatten():
    rgba = noise(6, 5, 4)
    out = gambaran.from_array(rgba).flatten()
    cover = rgba[..., 3:].astype(float) / 255
    expected = rgba[..., :3] * cover + 255 * (1 - cover)
    assert out.mode == "RGB"
    assert np.abs(pixels(out) - expected).max() <= 0.51
    black = gambaran.from_array(rgba).flatten(0)
    assert np.abs(pixels(black) - rgba[..., :3] * cover).max() <= 0.51


def test_drop_alpha_keeps_the_colour_channels():
    rgba = noise(6, 5, 4)
    out = gambaran.from_array(rgba).drop_alpha()
    assert (out.mode, out.hasalpha()) == ("RGB", False)
    np.testing.assert_array_equal(pixels(out), rgba[..., :3])

    plain = gambaran.from_array(noise(4, 5, 3))
    unchanged = plain.drop_alpha()
    assert (unchanged.mode, unchanged.hasalpha()) == ("RGB", False)
    np.testing.assert_array_equal(pixels(unchanged), pixels(plain))


def test_drop_alpha_keeps_the_mode_and_depth():
    gray = gambaran.from_array(noise(4, 5, 2)).drop_alpha()
    assert (gray.mode, gray.bit_depth) == ("L", 8)
    soft = gambaran.from_array(noise(4, 5, 2, dtype=np.float32)).drop_alpha()
    assert (soft.mode, soft.bit_depth, soft.is_float) == ("F", 32, True)

    inks = gambaran.from_array(noise(4, 5, 4)).convert("CMYKA")
    assert inks.drop_alpha().mode == "CMYK"
    yuv = gambaran.from_array(noise(4, 6, 4)).convert("YUVA", subsampling="4:2:2")
    dropped = yuv.drop_alpha()
    assert (dropped.mode, dropped.channels, dropped.subsampling) == ("YUV", 3, "4:2:2")


def test_drop_alpha_keeps_a_palette_image():
    indices = noise(4, 5, top=2)
    table = np.array([[255, 0, 0, 255], [0, 0, 255, 128]], np.uint8)
    image = gambaran.from_array(indices, "P", palette=table)
    assert image.hasalpha()
    dropped = image.drop_alpha()
    assert (dropped.mode, dropped.hasalpha()) == ("P", False)
    np.testing.assert_array_equal(pixels(dropped), indices)
    assert dropped.palette is not None
    np.testing.assert_array_equal(pixels(dropped.palette), table[:, :3])


@pytest.mark.parametrize("position", [(0, 0), (3, 2), (-2, -1), (8, 5), (40, 40)])
def test_paste_matches_pillow(position: tuple[int, int]):
    base, patch, mask = noise(8, 10, 3), noise(4, 5, 3) // 2, noise(4, 5) // 3 * 2
    canvas = Image.fromarray(base)
    canvas.paste(Image.fromarray(patch), position)
    ours = gambaran.from_array(base).paste(gambaran.from_array(patch), position)
    np.testing.assert_array_equal(pixels(ours), np.asarray(canvas))

    canvas = Image.fromarray(base)
    canvas.paste(Image.fromarray(patch), position, Image.fromarray(mask))
    ours = gambaran.from_array(base).paste(gambaran.from_array(patch), position, mask=gambaran.from_array(mask))
    assert np.abs(pixels(ours).astype(int) - np.asarray(canvas)).max() <= 1


def test_paste_converts_and_uses_alpha_as_a_mask():
    overlay = np.zeros((2, 2, 4), np.uint8)
    overlay[0] = (255, 255, 255, 255)
    patch = gambaran.from_array(overlay)
    out = gambaran.new("L", (2, 2), 10).paste(patch, mask=patch)
    assert pixels(out).tolist() == [[255, 255], [10, 10]]
    with pytest.raises(ValueError, match="size of what is pasted"):
        gambaran.new("L", (2, 2)).paste(patch, mask=gambaran.new("L", (1, 1)))


def test_join():
    left, right = noise(4, 3), noise(6, 2, 3)
    out = gambaran.join([gambaran.from_array(left), gambaran.from_array(right)])
    assert (out.mode, out.size) == ("RGB", (5, 6))
    np.testing.assert_array_equal(pixels(out)[:4, :3], np.repeat(left[..., None], 3, axis=2))
    np.testing.assert_array_equal(pixels(out)[:, 3:], right)
    assert (pixels(out)[4:, :3] == 255).all()

    down = gambaran.join([gambaran.from_array(left), gambaran.from_array(left)], "vertical")
    np.testing.assert_array_equal(pixels(down), np.vstack([left, left]))


@pytest.mark.parametrize(
    ("extend", "mode"), [("copy", "edge"), ("repeat", "wrap"), ("mirror", "symmetric"), ("black", "constant")]
)
def test_embed_matches_numpy_padding(extend: Any, mode: Any):
    array = noise(5, 4, 3)
    out = gambaran.from_array(array).embed(6, 7, 19, 22, extend=extend)
    expected = np.pad(array, ((7, 10), (6, 9), (0, 0)), mode)
    np.testing.assert_array_equal(pixels(out), expected)


def test_embed_background_and_negative_offsets():
    array = noise(5, 4)
    image = gambaran.from_array(array)
    out = image.embed(1, 1, 6, 7, background=9)
    np.testing.assert_array_equal(pixels(out), np.pad(array, 1, constant_values=9))
    np.testing.assert_array_equal(pixels(image.embed(-1, -2, 3, 3)), array[2:5, 1:4])
    with pytest.raises(ValueError, match="background"):
        image.embed(0, 0, 4, 4, extend="mirror", background=1)


def test_edits_keep_the_file_metadata():
    frames = [Image.new("L", (4, 4), value) for value in (0, 255)]
    data = BytesIO()
    frames[0].save(data, "gif", save_all=True, append_images=frames[1:])
    image = gambaran.open(data.getvalue())
    assert image.n_frames == 2
    assert image.crop((0, 0, 2, 2)).n_frames == 1

    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x010F] = "maker"
    data = BytesIO()
    Image.new("RGB", (4, 2)).save(data, "jpeg", exif=exif)
    for upright in (True, False):
        turned = gambaran.open(data.getvalue(), apply_orientation=upright).rot(90)
        assert turned.exif is not None
        read = Image.Exif()
        read.load(turned.exif)
        # Turning by hand leaves nothing for a viewer to turn again.
        assert (read.get(0x0112, 1), read[0x010F]) == (1, "maker")


def test_made_images_work_like_opened_ones():
    image = gambaran.from_array(noise(16, 24, 3), profile="display-p3")
    assert image.profile is not None
    assert image.resize((12, 8)).size == (12, 8)
    assert image.thumbnail((8, 8)).size == (8, 5)
    assert image.icc_transform("srgb").mode == "RGB"
    assert image.convert("L").mode == "L"
    assert image.load().frame(0) is not None
    assert image.tobytes() == pixels(image).tobytes()


@pytest.mark.parametrize("shape", [(23, 31), (23, 31, 3), (23, 31, 4)])
def test_median_matches_pillow(shape: tuple[int, ...]):
    array = noise(*shape)
    expected = np.asarray(Image.fromarray(array).filter(ImageFilter.MedianFilter(3)))
    np.testing.assert_array_equal(pixels(gambaran.from_array(array).median()), expected)
    expected = np.asarray(Image.fromarray(array).filter(ImageFilter.MedianFilter(5)))
    np.testing.assert_array_equal(pixels(gambaran.from_array(array).median(5)), expected)


def test_median_of_deep_images_and_bad_sizes():
    deep = noise(9, 9, dtype=np.uint16, top=65536)
    out = pixels(gambaran.from_array(deep).median())
    assert out[4, 4] == np.median(deep[3:6, 3:6])
    with pytest.raises(ValueError, match="odd"):
        gambaran.from_array(deep).median(4)


def pillow_palette(colours: list[tuple[int, int, int]]) -> Image.Image:
    image = Image.new("P", (1, 1))
    image.putpalette([value for colour in colours for value in colour])
    return image


@pytest.mark.parametrize("entries", [2, 5, 16, 256])
@pytest.mark.parametrize("dither", ["floyd-steinberg", None])
@pytest.mark.parametrize("width", [1, 2, 61])
def test_quantize_to_a_palette_matches_pillow(entries: int, dither: Any, width: int):
    array = noise(40, width, 3)
    colours = noise(entries, 3)
    reference = Image.fromarray(array).quantize(
        palette=pillow_palette(colours.tolist()),
        dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE,
    )
    ours = gambaran.from_array(array).quantize(colours, dither=dither)
    assert ours.mode == "P"
    np.testing.assert_array_equal(pixels(ours), np.asarray(reference))


@pytest.mark.parametrize("dither", ["floyd-steinberg", None])
def test_quantize_gray_levels(dither: Any):
    ramp = np.tile(np.arange(256, dtype=np.uint8), (16, 1))
    shades = [0, 64, 128, 192, 255]
    ours = gambaran.from_array(ramp).quantize(shades, dither=dither)
    shown = pixels(ours.convert("L")).astype(int)
    assert set(np.unique(shown)) <= set(shades)
    # Pillow only does this right for RGB input: gray is the same picture.
    reference = (
        Image
        .fromarray(ramp)
        .convert("RGB")
        .quantize(
            palette=pillow_palette([(v, v, v) for v in shades]),
            dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE,
        )
    )
    np.testing.assert_array_equal(pixels(ours), np.asarray(reference))
    assert np.abs(shown.mean(axis=0) - ramp[0]).mean() < (6 if dither else 20)


def test_quantize_picks_colours():
    array = np.array([[(10, 20, 30), (200, 0, 0)], [(0, 200, 0), (10, 20, 30)]], np.uint8)
    out = gambaran.from_array(array).quantize(colors=8)
    assert out.palette is not None
    assert len(np.asarray(out.palette)) == 3
    np.testing.assert_array_equal(pixels(out.convert("RGB")), array)

    many = gambaran.from_array(noise(64, 64, 3)).quantize(colors=16)
    assert many.palette is not None
    assert len(np.asarray(many.palette)) == 16

    again = gambaran.from_array(noise(64, 64, 3)).quantize(many, dither=None)
    assert again.palette is not None
    np.testing.assert_array_equal(np.asarray(again.palette), np.asarray(many.palette))


def test_quantize_with_alpha_and_refusals():
    rgba = noise(8, 8, 4)
    out = gambaran.from_array(rgba).quantize(colors=64)
    assert out.hasalpha()
    np.testing.assert_array_equal(pixels(out.convert("RGBA")), rgba)
    with pytest.raises(ValueError, match="flatten"):
        gambaran.from_array(rgba).quantize([0, 255])
    with pytest.raises(ValueError, match="not both"):
        gambaran.from_array(rgba).quantize([0, 255], colors=2)
    with pytest.raises(ValueError, match="8-bit"):
        gambaran.new("L", (2, 2), bit_depth=16).quantize(colors=2)
    with pytest.raises(ValueError, match="1 to 256"):
        gambaran.new("L", (2, 2)).quantize([(0, 0)])


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_palette_bit_depth_is_the_files(bits: int):
    image = Image.new("P", (8, 8))
    image.putpalette([value for entry in range(2**bits) for value in (entry, entry, entry)])
    data = BytesIO()
    image.save(data, "png", bits=bits)
    opened_image = gambaran.open(data.getvalue())
    assert (opened_image.palette_bit_depth, opened_image.crop((0, 0, 4, 4)).palette_bit_depth) == (bits, bits)
    assert opened_image.convert("RGB").palette_bit_depth is None


def test_gray_defaults_to_bt709_weights():
    array = noise(8, 8, 3)
    expected = array @ [0.2126, 0.7152, 0.0722]
    assert np.abs(pixels(gambaran.from_array(array).convert("L")) - expected).max() <= 0.51


def test_convert_with_weights():
    array = noise(8, 8, 3)
    out = gambaran.from_array(array).convert("L", weights=(0.2126, 0.7152, 0.0722))
    expected = array @ [0.2126, 0.7152, 0.0722]
    assert np.abs(pixels(out) - expected).max() <= 0.51
    with pytest.raises(ValueError, match="weights"):
        gambaran.from_array(array).convert("RGB", weights=(1, 0, 0))


def described(image: gambaran.Image) -> tuple[Any, ...]:
    return (
        image.mode,
        image.size,
        image.bit_depth,
        image.subsampling,
        image.cicp,
        image.icc_profile,
        image.exif,
        image.dpi,
    )


@pytest.mark.parametrize(
    "name",
    ["tiff-ycbcr-420.tiff", "tiff-alpha-unassociated.tiff", "tiff-half.tiff"],
)
def test_with_planes_changes_only_the_samples(name: str):
    source = gambaran.open(FIXTURES / name)
    planes = [np.asarray(plane)[::-1] for plane in source.planes]
    made = source.with_planes(planes)
    assert described(made) == described(source)
    for got, want in zip(made.planes, planes, strict=True):
        np.testing.assert_array_equal(pixels(got), want)


def test_with_planes_keeps_metadata_and_palette():
    buffer = BytesIO()
    exif = Image.Exif()
    exif[0x010F] = "maker"
    Image.new("RGB", (8, 6)).save(buffer, "JPEG", exif=exif, dpi=(300, 300), icc_profile=b"x" * 200)
    source = gambaran.open(buffer.getvalue())
    made = source.with_planes(source.planes)
    assert source.exif and source.dpi and source.icc_profile
    assert described(made) == described(source)

    indexed = gambaran.from_array(noise(4, 5, top=2), "P", palette=noise(2, 3))
    made = indexed.with_planes([1 - pixels(indexed)])
    assert made.palette is not None and indexed.palette is not None
    np.testing.assert_array_equal(pixels(made.palette), pixels(indexed.palette))
    with pytest.raises(ValueError, match="palette"):
        indexed.with_planes([np.full((4, 5), 2, np.uint8)])


def test_with_palette_changes_only_the_colours():
    buffer = BytesIO()
    Image.new("P", (8, 6)).save(buffer, "PNG", dpi=(300, 300))
    source = gambaran.open(buffer.getvalue())
    assert source.palette is not None
    colours = 255 - pixels(source.palette)
    made = source.with_palette(colours)
    assert described(made) == described(source)
    assert made.palette is not None
    np.testing.assert_array_equal(pixels(made.palette), colours)
    np.testing.assert_array_equal(pixels(made), pixels(source))
    with pytest.raises(ValueError, match="shape"):
        source.with_palette(np.zeros((colours.shape[0] + 1, colours.shape[1]), np.uint8))
    with pytest.raises(TypeError):
        source.with_palette(colours.astype(np.uint16))
    with pytest.raises(ValueError, match="palette"):
        gambaran.new("L", (2, 2)).with_palette(colours)


@pytest.mark.parametrize("mode", ["LAB", "LABA"])
def test_lab_changes_depth_and_stays_lab(mode: Literal["LAB", "LABA"]):
    array = noise(4, 5, len(mode))
    source = gambaran.from_array(array, mode)
    wide = source.convert(mode, bit_depth=16)
    assert (wide.mode, wide.bit_depth) == (mode, 16)
    np.testing.assert_array_equal(pixels(wide), array.astype(np.uint16) * 257)
    np.testing.assert_array_equal(pixels(wide.convert(mode, bit_depth=8)), array)
    with pytest.raises(gambaran.DecodeError, match="icc_transform"):
        gambaran.new("RGB", (2, 2)).convert(mode)


def test_with_planes_refuses_what_does_not_fit():
    image = gambaran.new("RGB", (5, 4), bit_depth=10)
    good = np.zeros((4, 5, 3), np.uint16)
    for planes in ([], [good, good], [good[:3]], [good + 1024]):
        with pytest.raises(ValueError):
            image.with_planes(planes)
    with pytest.raises(TypeError):
        image.with_planes([good.astype(np.uint8)])


@pytest.mark.parametrize(
    ("mode", "dtype", "values"),
    [
        ("I;16", np.uint16, [0, 1, 10, 65535]),
        ("I;16S", np.int16, [-32768, -5, 10, 32767]),
        ("I;32", np.uint32, [0, 1, 4_000_000_000, 4_294_967_295]),
        ("I;32S", np.int32, [-2_147_483_648, -5, 10, 2_147_483_647]),
    ],
)
def test_integer_modes_keep_their_samples(mode: str, dtype: type, values: list[int]):
    array = np.array([values], dtype=dtype)
    image = gambaran.from_array(array)
    assert (image.mode, image.bit_depth, image.is_float) == (mode, np.dtype(dtype).itemsize * 8, False)
    assert np.asarray(image).dtype == dtype
    np.testing.assert_array_equal(np.asarray(image), array)
    for out in (image.crop((0, 0, 4, 1)), image.resize((2, 1), "nearest"), image.blur(0.5)):
        assert (out.mode, np.asarray(out).dtype) == (mode, dtype)


def test_integer_modes_convert_between_widths():
    image = gambaran.from_array(np.array([[-5, 10]], np.int16))
    wide = image.convert("I;32S")
    assert (wide.mode, wide.bit_depth, np.asarray(wide).dtype) == ("I;32S", 32, np.int32)
    np.testing.assert_array_equal(np.asarray(wide), [[-327_680, 655_360]])
    np.testing.assert_array_equal(np.asarray(wide.convert("I;16S")), [[-5, 10]])


def test_signed_modes_refuse_what_has_no_counterpart():
    image = gambaran.from_array(np.array([[-5, 10]], np.int16))
    with pytest.raises(gambaran.DecodeError, match="alpha"):
        image.convert("LA")
    with pytest.raises(ValueError, match="signed"):
        image.lut([0] * 65536)
    with pytest.raises(gambaran.DecodeError, match="histogram"):
        image.histogram()
    with pytest.raises(ValueError, match="unsigned"):
        image.tonemap()
    with pytest.raises(ValueError, match="unsigned"):
        image.icc_transform("srgb")


def test_signed_extrema_and_plane_replacement():
    image = gambaran.from_array(np.array([[-5, 10], [20, -30]], np.int16))
    assert image.extrema() == (-30, 20)
    replaced = image.with_planes([np.array([[1, 2], [3, 4]], np.int16)])
    assert (replaced.mode, np.asarray(replaced).dtype) == ("I;16S", np.int16)
    np.testing.assert_array_equal(np.asarray(replaced), [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="32-bit integer"):
        gambaran.from_array(np.array([[1]], np.uint32)).lut([0] * 65536)


@pytest.mark.parametrize("channels", [3, 4])
def test_unsigned_32_bit_colour_keeps_its_samples(channels: int):
    array = np.arange(2 * 3 * channels, dtype=np.uint32).reshape(2, 3, channels) * 1_000_000_007
    image = gambaran.from_array(array)
    mode = "RGB" if channels == 3 else "RGBA"
    assert (image.mode, image.bit_depth, image.is_float) == (mode, 32, False)
    assert np.asarray(image).dtype == np.uint32
    np.testing.assert_array_equal(np.asarray(image), array)
    resized = image.resize((1, 1), "nearest")
    assert (resized.mode, np.asarray(resized).dtype) == (mode, np.uint32)
