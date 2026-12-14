from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from PIL import Image, ImageCms

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"

# Fixtures the suite keeps precisely because they cannot be read, plus the
# HEIC kinds hpvcd does not handle and files that are not images.
REFUSED = {
    "alpha-jp2-grayalpha-unlabelled.jp2",
    "animation-elst-skip.avif",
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
    # Says LZW and is not.
    "tiff-ycbcr-lzw.tiff",
    "tiff-ycbcr-16bit.tiff",
    "yuv420p12.y4m",
    "yuv422p12.y4m",
}


@pytest.mark.parametrize("path", sorted(FIXTURES.iterdir()), ids=lambda path: path.name)
def test_every_fixture_decodes_as_its_header_says(path: Path):
    if path.name in REFUSED:
        with pytest.raises(gambaran.DecodeError):
            gambaran.open(path).load()
        return
    image = gambaran.open(path)
    full = (image.height, image.width)
    if image.mode in ("YUV", "YUVA"):
        planes = [np.asarray(plane) for plane in image.planes]
        assert image.subsampling
        across, down = {"4:2:0": (2, 2), "4:2:2": (2, 1), "4:4:0": (1, 2), "4:4:4": (1, 1)}[image.subsampling]
        chroma = (image.height // down, image.width // across)
        assert [plane.shape for plane in planes] == [full, chroma, chroma, full][: image.channels]
        assert b"".join(plane.tobytes() for plane in planes) == image.tobytes()
        with pytest.raises(TypeError, match="planar"):
            np.asarray(image)
    else:
        pixels = np.asarray(image)
        assert pixels.shape == full + ((image.channels,) if image.channels > 1 else ())
        assert not pixels.flags.writeable
        assert pixels.tobytes() == image.tobytes()

    converted = image.convert()
    assert converted.mode in ("L", "LA", "I;16", "I;16S", "I;32", "I;32S", "F", "RGB", "RGBA")
    pixels = np.asarray(converted)
    assert pixels.shape == full + ((converted.channels,) if converted.channels > 1 else ())
    if image.mode == "P":
        palette = np.asarray(image.palette)
        looked_up = palette[np.asarray(image)]
        channels = min(palette.shape[1], converted.channels)
        visible = looked_up[..., 3] > 0 if palette.shape[1] == 4 else np.ones(full, bool)
        assert np.array_equal(looked_up[..., :channels][visible], pixels[..., :channels][visible])


@pytest.mark.parametrize("name", ["png", "gif", "bmp", "tiff", "tga"])
def test_palette_matches_pillow(name: str, tmp_path: Path):
    source = Image.fromarray(np.arange(48, dtype=np.uint8).reshape(6, 8), "L").convert("P")
    # a path, because a targa has no signature to be recognised by from bytes
    path = tmp_path / f"palette.{name}"
    source.save(path)
    image = gambaran.open(path)
    assert image.mode == "P"
    expected = np.asarray(Image.open(path).convert("RGB"))
    assert np.array_equal(np.asarray(image.palette)[np.asarray(image)][..., :3], expected)


@pytest.mark.parametrize("name", ["jpeg-arith.jpg", "jpeg-arith-progressive.jpg"])
def test_arithmetic_jpeg_matches_huffman(name: str):
    reference = gambaran.open(FIXTURES / "jpeg-arith-reference.jpg")
    image = gambaran.open(FIXTURES / name)
    assert (image.mode, image.size) == (reference.mode, reference.size)
    np.testing.assert_array_equal(np.asarray(image), np.asarray(reference))


@pytest.mark.parametrize("name", ["jpeg", "tiff"])
def test_cmyk_stays_cmyk(name: str):
    inks = np.full((8, 8, 4), (10, 80, 160, 30), np.uint8)
    data = BytesIO()
    Image.fromarray(inks, "CMYK").save(data, name, quality=100)
    image = gambaran.open(data.getvalue())
    assert (image.mode, image.channels) == ("CMYK", 4)
    expected = np.asarray(Image.open(data), np.int16)
    assert np.abs(np.asarray(image, np.int16) - expected).max() <= 1
    assert image.convert().mode == "RGB"


def test_cmyk_with_only_black_at_full_size():
    # c, m and y at half size under a full size k, which zune-jpeg 0.5.15 refused.
    path = FIXTURES / "cmyk-jhm17-420.jpg"
    np.testing.assert_array_equal(np.asarray(gambaran.open(path)), np.asarray(Image.open(path)))


def covered(length: int, to: int) -> np.ndarray:
    """How much of each of `length` samples falls into each of `to` outputs."""
    edges = np.arange(to + 1) * length / to
    at = np.arange(length)
    overlap = np.minimum(edges[1:, None], at + 1) - np.maximum(edges[:-1, None], at)
    return np.clip(overlap, 0, None) * to / length


@pytest.mark.parametrize("size", [(48, 32), (37, 29), (96, 5), (7, 64), (150, 100)])
def test_area_is_the_exact_average(size: tuple[int, int]):
    gray = np.random.default_rng(0).integers(0, 256, (64, 96), np.uint8)
    data = BytesIO()
    Image.fromarray(gray).save(data, "png")
    image = gambaran.open(data.getvalue())
    exact = covered(64, size[1]) @ gray @ covered(96, size[0]).T
    for depth, scale in ((8, 1), (16, 257), (32, 1 / 255)):
        got = np.asarray(image.convert(bit_depth=depth).resize(size, "area")) / scale
        # 8-bit takes the integer path, whose 14-bit weights add a little error
        # to the rounding.
        assert np.abs(got - exact).max() <= (0.55 if depth == 8 else 0.51), depth


def test_area_does_not_bleed_colour_from_transparent_pixels():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0] = (200, 100, 50, 255)
    rgba[1] = (0, 255, 0, 0)
    data = BytesIO()
    Image.fromarray(rgba, "RGBA").save(data, "png")
    assert np.asarray(gambaran.open(data.getvalue()).resize((1, 1), "area"))[0, 0].tolist() == [200, 100, 50, 128]


@pytest.mark.parametrize(("size", "subsampling"), [((16, 8), "4:2:0"), ((15, 8), "4:4:4"), ((16, 7), "4:4:4")])
def test_odd_sized_yuv_is_upsampled(size: tuple[int, int], subsampling: str):
    data = BytesIO()
    Image.new("RGB", size, (200, 30, 90)).save(data, "webp", quality=100)
    image = gambaran.open(data.getvalue())
    assert (image.mode, image.subsampling) == ("YUV", subsampling)
    chroma = (size[1], size[0]) if subsampling == "4:4:4" else (size[1] // 2, size[0] // 2)
    assert np.asarray(image.planes[1]).shape == chroma


def test_chroma_site_follows_the_samples():
    data = BytesIO()
    Image.new("RGB", (16, 8)).save(data, "webp", quality=100)
    image = gambaran.open(data.getvalue())
    unread = image.chroma_site
    assert unread == (0.5, 0.5)
    assert len(image.planes) == 3
    assert image.chroma_site == unread
    assert image.convert("YUV", subsampling="4:2:2").chroma_site == (0.5, 0.0)
    assert image.convert("YUV", subsampling="4:4:4").chroma_site is None
    assert image.convert("RGB").chroma_site is None


def test_exif_does_not_ask_for_a_second_rotation():
    exif = Image.Exif()
    exif[0x0112] = 6
    data = BytesIO()
    Image.new("RGB", (4, 2)).save(data, "jpeg", exif=exif)

    def tag(image: gambaran.Image) -> int:
        loaded = Image.Exif()
        loaded.load(image.exif or b"")
        return loaded[0x0112]

    upright = gambaran.open(data.getvalue())
    assert (upright.size, upright.orientation, tag(upright)) == ((2, 4), 6, 1)
    stored = gambaran.open(data.getvalue(), apply_orientation=False)
    assert (stored.size, tag(stored)) == ((4, 2), 6)


@pytest.mark.parametrize("name", ["alpha-la8.png", "av2-yuv420p10.avif", "tiff-gray32f-ramp.tiff"])
def test_float_output(name: str):
    path = FIXTURES / name
    plain = gambaran.open(path).convert()
    image = gambaran.open(path).convert(bit_depth=32)
    pixels = np.asarray(image)
    assert (pixels.dtype, image.is_float, image.bit_depth) == (np.float32, True, 32)
    white = 1 if plain.is_float else (1 << plain.bit_depth) - 1
    assert np.allclose(pixels, np.asarray(plain, np.float32) / white)


@pytest.mark.parametrize("alpha", [255, 90])
def test_lossy_webp_stays_yuv_and_converts_to_the_right_colours(alpha: int):
    data = BytesIO()
    mode = "RGB" if alpha == 255 else "RGBA"
    Image.new(mode, (16, 16), (255, 255, 255, alpha)[: len(mode)]).save(data, "webp", quality=100)
    image = gambaran.open(data.getvalue())
    assert (image.mode, image.cicp) == ("YUVA" if alpha < 255 else "YUV", (2, 2, 6, False))
    # limited range: white is stored as 235 and has to come back as 255
    assert np.asarray(image.planes[0])[0, 0] == 235
    pixels = np.asarray(image.convert())[0, 0]
    assert pixels.tolist() == [255, 255, 255, alpha][: len(mode)]


SOURCES = [
    "alpha-la8.png",
    "png-palette8.png",
    "tiff-cmyk8.tiff",
    "tiff-cmyk16.tiff",
    "av2-yuv420p10.avif",
    "alpha-rgba8.heic",
    "tiff-gray32f-ramp.tiff",
    "animation.gif",
    "orientation-heic-rot-90.heic",
]
MODES = ["L", "LA", "F", "RGB", "RGBA", "CMYK", "CMYKA", "YUV", "YUVA"]


def shapes(image: gambaran.Image) -> list[tuple[int, ...]]:
    return [np.asarray(plane).shape for plane in image.planes]


@pytest.mark.parametrize("name", SOURCES)
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_from_every_kind_of_source(name: str, mode: Any):
    source = gambaran.open(FIXTURES / name)
    image = source.convert(mode)
    expected = "I;16" if mode == "L" and source.bit_depth in (10, 12, 16) else mode
    assert (image.mode, image.size) == (expected, source.size)
    full = (image.height, image.width)
    if mode.startswith("YUV"):
        assert [shape[0] <= full[0] and shape[1] <= full[1] for shape in shapes(image)] == [True] * image.channels
    else:
        assert shapes(image) == [full + ((image.channels,) if image.channels > 1 else ())]
    # a converted image converts again, from what it holds now
    assert image.convert("RGB").size == source.size


@pytest.mark.parametrize("bit_depth", [8, 10, 12, 16, 32])
def test_bit_depths(bit_depth: Literal[8, 10, 12, 16, 32]):
    image = gambaran.open(FIXTURES / "av2-yuv420p10.avif").convert("RGB", bit_depth=bit_depth)
    expected = np.float32 if bit_depth == 32 else np.uint16 if bit_depth > 8 else np.uint8
    assert (image.bit_depth, np.asarray(image).dtype) == (bit_depth, expected)


def rgb_image(width: int = 16, height: int = 8) -> gambaran.Image:
    pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
    data = BytesIO()
    Image.fromarray(pixels, "RGB").save(data, "png")
    return gambaran.open(data.getvalue())


@pytest.mark.parametrize(("matrix", "kr", "kb"), [("bt601", 0.299, 0.114), ("bt709", 0.2126, 0.0722)])
@pytest.mark.parametrize("full_range", [True, False])
def test_rgb_to_yuv_follows_the_equations(matrix: Literal["bt601", "bt709"], kr: float, kb: float, full_range: bool):
    source = rgb_image()
    image = source.convert("YUV", matrix=matrix, full_range=full_range)
    assert image.cicp is not None
    assert (image.subsampling, image.cicp[3]) == ("4:4:4", full_range)
    r, g, b = np.moveaxis(np.asarray(source) / 255, -1, 0)
    y = kr * r + (1 - kr - kb) * g + kb * b
    planes = [y, (b - y) / (2 - 2 * kb), (r - y) / (2 - 2 * kr)]
    scale = [255, 255, 255] if full_range else [219, 224, 224]
    offset = [0, 128, 128] if full_range else [16, 128, 128]
    for plane, ideal, size, zero in zip(image.planes, planes, scale, offset, strict=True):
        assert np.abs(np.asarray(plane) - np.clip(ideal * size + zero, 0, 255)).max() <= 1.5


def test_yuv_to_yuv_keeps_the_luma_and_changes_only_what_was_asked():
    source = rgb_image().convert("YUV", subsampling="4:2:0", matrix="bt709")
    assert source.subsampling == "4:2:0"
    deeper = source.convert("YUV", bit_depth=10)
    assert deeper.cicp is not None
    assert (deeper.subsampling, deeper.cicp[2], deeper.bit_depth) == ("4:2:0", 1, 10)
    expected = np.rint(np.asarray(source.planes[0], np.float64) * 1023 / 255)
    assert np.array_equal(np.asarray(deeper.planes[0]), expected)
    assert source.chroma_site == deeper.chroma_site == (0.5, 0.5)
    wider = source.convert("YUV", subsampling="4:4:4")
    assert np.array_equal(np.asarray(wider.planes[0]), np.asarray(source.planes[0]))
    assert shapes(wider) == [(8, 16)] * 3


def test_odd_sizes_are_not_subsampled():
    image = rgb_image(15, 8).convert("YUV", subsampling="4:2:0")
    assert (image.subsampling, shapes(image)) == ("4:4:4", [(8, 15)] * 3)


def test_gray_and_cmyk_follow_pillow():
    source = rgb_image()
    pillow = Image.fromarray(np.asarray(source), "RGB")
    bt601 = (0.299, 0.587, 0.114)
    gray = np.asarray(source.convert("L", weights=bt601), np.int16)
    assert np.abs(gray - np.asarray(pillow.convert("L"), np.int16)).max() <= 1
    floats = np.asarray(source.convert("F", weights=bt601))
    assert np.abs(floats * 255 - np.asarray(pillow.convert("F"))).max() <= 0.01
    assert np.array_equal(np.asarray(source.convert("CMYK")), np.asarray(pillow.convert("CMYK")))


def test_conversions_do_not_bring_colour_back():
    pixels = np.asarray(rgb_image().convert("L").convert("RGB"))
    assert np.array_equal(pixels[..., 0], pixels[..., 1])
    assert np.array_equal(pixels[..., 0], pixels[..., 2])


def test_a_profile_is_dropped_when_it_stops_describing_the_pixels():
    source = gambaran.open(FIXTURES / "webp-icc.webp")
    assert source.convert("RGB").icc_profile == source.icc_profile is not None
    assert source.convert("L").icc_profile is None
    assert source.convert("CMYK").icc_profile is None


@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        (("P",), {}, "palette"),
        (("HSV",), {}, "unknown mode"),
        (("RGB",), {"bit_depth": 9}, "bit_depth"),
        (("F",), {"bit_depth": 8}, "float"),
        (("YUV",), {"bit_depth": 16}, "8, 10 or 12"),
        (("RGB",), {"matrix": "bt709"}, "YUV only"),
        (("YUV",), {"subsampling": "4:1:1"}, "subsampling"),
        (("YUV",), {"matrix": "bt1886"}, "matrix"),
    ],
)
def test_conversions_that_are_refused(args: tuple, kwargs: dict, message: str):
    with pytest.raises(ValueError, match=message):
        rgb_image().convert(*args, **kwargs)


@pytest.mark.parametrize("name", ["bmp-rgb32.bmp", "bmp-rgb32-v5.bmp"])
def test_32_bit_bitmaps_keep_red_and_blue_apart(name: str):
    path = FIXTURES / name
    assert np.array_equal(np.asarray(gambaran.open(path)), np.asarray(Image.open(path).convert("RGB")))


def test_16_bit_png_samples_are_native_endian():
    pixels = np.asarray(gambaran.open(FIXTURES / "alpha-rgba16.png"))
    # pillow keeps the high byte of each sample
    assert np.array_equal(pixels >> 8, np.asarray(Image.open(FIXTURES / "alpha-rgba16.png")))


def pixels_of(path: Path, threads: int) -> list[bytes] | str:
    try:
        image = gambaran.open(path, threads=threads)
        return [bytes(memoryview(plane)) for i in range(image.n_frames) for plane in image.frame(i).planes]
    except gambaran.DecodeError as error:
        return str(error)


def test_the_thread_count_does_not_change_the_pixels():
    for path in sorted(FIXTURES.iterdir()):
        one = pixels_of(path, 1)
        assert pixels_of(path, 8) == one == pixels_of(path, -1), path.name


@pytest.mark.parametrize("threads", [0, -2, 257])
def test_a_thread_count_out_of_range_is_refused(threads: int):
    with pytest.raises(ValueError, match="threads"):
        gambaran.open(FIXTURES / "alpha-rgba8.png", threads=threads)


KERNELS = [
    "bilinear",
    "nearest",
    "cubic",
    "mitchell-netravalli",
    "catmull-rom",
    "hermite",
    "bspline",
    "hann",
    "bicubic",
    "hamming",
    "hanning",
    "ewa-hanning",
    "blackman",
    "ewa-blackman",
    "welch",
    "quadric",
    "ewa-quadric",
    "gaussian",
    "sphinx",
    "bartlett",
    "robidoux",
    "ewa-robidoux",
    "robidoux-sharp",
    "ewa-robidoux-sharp",
    "spline16",
    "spline36",
    "spline64",
    "kaiser",
    "bartlett-hann",
    "box",
    "bohman",
    "lanczos2",
    "lanczos3",
    "lanczos4",
    "lanczos5",
    "lanczos6",
    "lanczos2-jinc",
    "lanczos3-jinc",
    "lanczos4-jinc",
    "lanczos5-jinc",
    "lanczos6-jinc",
    "ewa-lanczos3",
    "ginseng",
    "ewa-ginseng",
    "ewa-lanczos-sharp",
    "ewa-lanczos4-sharpest",
    "ewa-lanczos-soft",
    "haasn-soft",
    "lagrange2",
    "lagrange3",
    "ewa-mitchell-netravalli",
    "ewa-catmull-rom",
    "area",
    "linear",
    "mitchell",
]


def image_of(array: np.ndarray) -> gambaran.Image:
    data = BytesIO()
    Image.fromarray(array).save(data, "png")
    return gambaran.open(data.getvalue())


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("name", [*SOURCES, "cicp-rgb8.avif", "webp-icc.webp"])
def test_every_kind_of_source_resizes(name: str, linear: bool):
    source = gambaran.open(FIXTURES / name)
    image = source.resize((12, 10), linear=linear)
    assert image.size == (12, 10)
    assert image.mode == (
        "RGBA" if source.mode == "P" and source.channels == 4 else "RGB" if source.mode == "P" else source.mode
    )
    assert (image.bit_depth, image.icc_profile) == (source.bit_depth, source.icc_profile)
    assert np.asarray(image.planes[0]).shape[:2] == (10, 12)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bit_depth", [8, 10, 12, 16, 32])
@pytest.mark.parametrize("linear", [False, True])
def test_a_flat_colour_stays_flat_in_every_layout(mode: Any, bit_depth: Any, linear: bool):
    if (mode == "F" and bit_depth != 32) or (mode.startswith("YUV") and bit_depth > 12):
        pytest.skip("no such layout")
    colour = (200, 90, 40)
    source = image_of(np.full((8, 8, 3), colour, np.uint8))
    options: Any = {"subsampling": "4:2:0"} if mode.startswith("YUV") else {}
    converted = source.convert(mode, bit_depth=bit_depth, **options)
    resized = converted.resize((4, 4), linear=linear)
    assert (resized.mode, resized.bit_depth, resized.subsampling) == (converted.mode, bit_depth, converted.subsampling)
    expected = np.asarray(converted.convert("RGB", bit_depth=8)).astype(int)[0, 0]
    assert np.abs(np.asarray(resized.convert("RGB", bit_depth=8)).astype(int) - expected).max() <= 2


@pytest.mark.parametrize(
    ("kernel", "pillow"),
    [("nearest", "NEAREST"), ("linear", "BILINEAR"), ("catmull-rom", "BICUBIC"), ("lanczos3", "LANCZOS")],
)
def test_resizing_follows_pillow(kernel: Any, pillow: str):
    coarse = np.random.default_rng(0).integers(0, 256, (10, 15, 3), np.uint8)
    smooth = Image.fromarray(coarse).resize((150, 100), Image.Resampling.BICUBIC)
    ours = np.asarray(image_of(np.asarray(smooth)).resize((50, 33), kernel)).astype(int)
    theirs = np.asarray(smooth.resize((50, 33), getattr(Image.Resampling, pillow))).astype(int)
    assert np.abs(ours - theirs).mean() < 0.5


@pytest.mark.parametrize("kernel", KERNELS)
def test_every_kernel_works_on_every_sample_type_and_channel_count(kernel: Any):
    source = image_of(np.random.default_rng(0).integers(0, 256, (24, 32, 4), np.uint8))
    for mode in ("L", "LA", "RGB", "RGBA"):
        for bit_depth in (8, 12, 32):
            converted = source.convert(mode, bit_depth=bit_depth)
            for size in ((11, 7), (47, 39)):
                out = converted.resize(size, kernel)
                assert (out.size, out.mode, out.bit_depth) == (size, converted.mode, bit_depth)
                values = np.asarray(out)
                assert np.isfinite(values).all() and values.max() > 0, (mode, bit_depth, size)


def test_transparent_colour_does_not_bleed():
    array = np.zeros((16, 16, 4), np.uint8)
    array[:, :8] = (255, 0, 0, 255)
    array[:, 8:] = (0, 255, 0, 0)
    out = np.asarray(image_of(array).resize((5, 5)))
    assert out[out[..., 3] > 8][:, 1].max() == 0


def test_scale_and_odd_yuv_sizes():
    source = rgb_image(16, 8)
    assert source.resize(scale=0.5).size == (8, 4)
    assert source.resize(scale=(2, 0.5)).size == (32, 4)
    yuv = source.convert("YUV", subsampling="4:2:0")
    assert yuv.resize((8, 4)).subsampling == "4:2:0"
    assert yuv.resize((7, 4)).subsampling == "4:4:4"


def test_thumbnail_fits_crops_and_never_enlarges():
    source = rgb_image(40, 20)
    assert source.thumbnail((10, 10)).size == (10, 5)
    assert source.thumbnail((10, 10), crop=True).size == (10, 10)
    assert source.thumbnail((100, 100)).size == (40, 20)
    yuv = source.convert("YUV").thumbnail((10, 10))
    assert (yuv.mode, yuv.icc_profile) == ("RGB", None)


def test_thumbnail_moves_other_colour_spaces_to_srgb():
    # flat, so that filtering in one space or the other cannot differ
    source = image_of(np.full((32, 32, 3), (200, 90, 40), np.uint8))
    wide = source.icc_transform("display-p3")
    small = wide.thumbnail((8, 8))
    assert small.icc_profile is not None and small.icc_profile != wide.icc_profile
    assert np.abs(np.asarray(small).astype(int) - (200, 90, 40)).max() <= 2


def lcms(data: bytes) -> ImageCms.ImageCmsProfile:
    return ImageCms.ImageCmsProfile(BytesIO(data))


@pytest.mark.parametrize("name", ["display-p3", "adobe-rgb", "bt2020", "prophoto", "gray", "srgb"])
def test_icc_transform_follows_lcms(name: Any):
    source = rgb_image(64, 64)
    out = source.icc_transform(name)
    assert out.icc_profile is not None
    transform = ImageCms.buildTransform(
        ImageCms.createProfile("sRGB"),
        lcms(out.icc_profile),
        "RGB",
        out.mode,
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
    )
    theirs = ImageCms.applyTransform(Image.fromarray(np.asarray(source)), transform)
    assert np.abs(np.asarray(out).astype(int) - np.asarray(theirs)).max() <= 4


def test_icc_transform_reads_the_embedded_profile_and_keeps_alpha():
    source = gambaran.open(FIXTURES / "alpha-rgba8.png")
    wide = source.icc_transform("prophoto")
    back = wide.icc_transform("srgb")
    assert np.array_equal(np.asarray(wide)[..., 3], np.asarray(source)[..., 3])
    assert np.abs(np.asarray(back).astype(int) - np.asarray(source)).mean() < 2


def test_colour_codes_are_used_when_there_is_no_profile():
    source = gambaran.open(FIXTURES / "tiff-gray32f-ramp.tiff")
    # a float file holds linear light, so sRGB encoding brightens it
    out = source.icc_transform("srgb")
    assert (out.mode, out.bit_depth) == ("RGB", 32)
    assert np.asarray(out).mean() > np.asarray(source).mean() + 0.05


def test_converting_to_float_does_not_make_values_linear():
    source = rgb_image()
    wide = source.convert("RGB", bit_depth=32)
    expected = np.asarray(source) / 255
    assert np.abs(np.asarray(wide.icc_transform("srgb")) - expected).max() < 0.01
    # and linear filtering still goes through the curve
    plain = np.asarray(source.resize((8, 8), linear=True)) / 255
    # float keeps the filter's undershoot, which integers clip
    resized = np.asarray(wide.resize((8, 8), linear=True)).clip(0, 1)
    assert np.abs(resized - plain).max() < 0.01


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda image: image.resize(), "size or scale"),
        (lambda image: image.resize((4, 4), scale=2), "size or scale"),
        (lambda image: image.resize((0, 4)), "side"),
        (lambda image: image.resize(scale=-1), "above zero"),
        (lambda image: image.resize((4, 4), "no-such-kernel"), "kernel"),
        (lambda image: image.icc_transform("rec601"), "unknown profile"),
        (lambda image: image.icc_transform(b"not a profile"), "colour transform"),
        (lambda image: image.icc_transform("srgb", intent="vivid"), "intent"),
    ],
)
def test_operations_that_are_refused(call: Any, message: str):
    with pytest.raises(ValueError, match=message):
        call(rgb_image())


def against_lcms(source: gambaran.Image, profile: gambaran.Profile, mode: str = "RGB") -> int:
    """The furthest our transform from sRGB is from LittleCMS's, in 8-bit steps."""
    transform = ImageCms.buildTransform(
        ImageCms.createProfile("sRGB"),
        lcms(profile.tobytes()),
        "RGB",
        mode,
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
    )
    theirs = ImageCms.applyTransform(Image.fromarray(np.asarray(source)), transform)
    return int(np.abs(np.asarray(source.icc_transform(profile)).astype(int) - np.asarray(theirs)).max())


def test_profiles_can_be_read():
    p3 = gambaran.Profile("display-p3")
    assert (p3.color_space, p3.transfer, p3.description) == ("RGB", "srgb", "Display P3")
    assert p3.primaries == ((0.68, 0.32), (0.265, 0.69), (0.15, 0.06))
    assert p3.white_point == pytest.approx((0.3127, 0.329), abs=2e-4)
    assert gambaran.Profile("prophoto").white_point == pytest.approx((0.3457, 0.3585), abs=2e-4)
    assert gambaran.Profile("gray").color_space == "GRAY"
    assert gambaran.Profile(bytes(p3)).primaries == p3.primaries
    assert gambaran.Profile(p3).tobytes() == p3.tobytes()


@pytest.mark.parametrize("transfer", [1.0, 2.2, "linear", "bt709", [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]])
def test_a_profile_built_from_its_parts_follows_lcms(transfer: Any):
    primaries = ((0.68, 0.32), (0.265, 0.69), (0.15, 0.06))
    profile = gambaran.Profile.rgb(primaries, transfer=transfer, description="mine")
    assert (profile.description, profile.primaries) == ("mine", primaries)
    assert profile.white_point == pytest.approx((0.3127, 0.329), abs=2e-4)
    assert against_lcms(rgb_image(64, 64), profile) <= 4


def test_replacing_a_part_changes_the_pixels():
    source = rgb_image(64, 64)
    srgb = gambaran.Profile("srgb")
    flat = srgb.replace(transfer=1.0)
    assert (flat.transfer, flat.primaries) == (1.0, srgb.primaries)
    # linear light is darker than sRGB code values
    assert np.asarray(source.icc_transform(flat)).mean() < np.asarray(source).mean() - 20
    wide = srgb.replace(primaries="bt2020")
    assert wide.primaries == gambaran.Profile("bt2020").primaries and wide.transfer == "srgb"
    warm = srgb.replace(white_point="d50")
    assert warm.white_point == pytest.approx((0.3457, 0.3585), abs=2e-4)
    assert warm.primaries == srgb.primaries
    assert against_lcms(source, warm) <= 4
    table = srgb.replace(transfer=[(v / 255) ** 2 for v in range(256)])
    assert len(table.transfer) == 256  # pyrefly: ignore[bad-argument-type]
    assert against_lcms(source, table) <= 4


def test_gray_profiles_from_parts():
    profile = gambaran.Profile.gray(1.8)
    assert (profile.color_space, profile.transfer, profile.primaries) == ("GRAY", 1.8, None)
    assert rgb_image().icc_transform(profile).mode == "L"
    assert against_lcms(rgb_image(64, 64), gambaran.Profile.gray(), "L") <= 4


def test_a_profile_can_be_assigned_without_converting():
    source = rgb_image()
    tagged = source.with_profile(gambaran.Profile("display-p3"))
    assert np.array_equal(np.asarray(tagged), np.asarray(source))
    assert tagged.profile is not None and tagged.profile.description == "Display P3"
    assert not np.array_equal(np.asarray(tagged.icc_transform("srgb")), np.asarray(source))
    assert tagged.with_profile(None).profile is None
    palette = gambaran.open(FIXTURES / "png-palette256.png").with_profile("srgb")
    assert palette.mode == "P" and palette.load().icc_profile is not None
    with pytest.raises(ValueError, match="another kind"):
        source.with_profile("gray")


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: gambaran.Profile.rgb("rec601"), "primaries"),  # pyrefly: ignore[bad-argument-type]
        (lambda: gambaran.Profile.rgb(((2.0, 1.0), (0.3, 0.6), (0.15, 0.06))), "chromaticity"),
        (lambda: gambaran.Profile("srgb").replace(transfer=-1.0), "gamma"),
        (lambda: gambaran.Profile("srgb").replace(transfer=[1.0, 2.0]), "parametric terms"),
        (lambda: gambaran.Profile("srgb").replace(white_point="d55"), "white point"),  # pyrefly: ignore[bad-argument-type]
        (lambda: gambaran.Profile("gray").replace(primaries="srgb"), "no primaries"),
    ],
)
def test_profiles_that_are_refused(call: Any, message: str):
    with pytest.raises(ValueError, match=message):
        call()


PROFILES = [
    "srgb",
    "display-p3",
    "display-p3-pq",
    "dci-p3",
    "adobe-rgb",
    "prophoto",
    "bt2020",
    "bt2020-pq",
    "bt2020-hlg",
    "aces2065-1",
    "acescg",
    "lab",
    "gray",
]
PRIMARIES = [
    "srgb",
    "bt709",
    "bt470m",
    "bt470bg",
    "bt601",
    "smpte240",
    "film",
    "bt2020",
    "xyz",
    "smpte431",
    "dci-p3",
    "display-p3",
    "smpte432",
    "ebu3213",
    "adobe-rgb",
    "prophoto",
    "aces2065-1",
    "acescg",
]
TRANSFERS = [
    "bt709",
    "bt470m",
    "bt470bg",
    "bt601",
    "smpte240",
    "linear",
    "log100",
    "log100-sqrt10",
    "iec61966-2-4",
    "bt1361",
    "srgb",
    "bt2020-10",
    "bt2020-12",
    "pq",
    "smpte428",
    "hlg",
]
SYSTEM_PROFILES = Path("/System/Library/ColorSync/Profiles")
needs_cmyk = pytest.mark.skipif(
    not (SYSTEM_PROFILES / "Generic CMYK Profile.icc").exists(), reason="no CMYK profile on this system"
)


@pytest.mark.parametrize("name", PROFILES)
def test_every_built_in_profile_is_a_target_and_a_source(name: Any):
    source = image_of(np.full((4, 4, 3), (200, 90, 40), np.uint8)).convert("RGB", bit_depth=16)
    there = source.icc_transform(name)
    back = there.icc_transform("srgb")
    assert there.profile is not None and there.mode in ("RGB", "L", "I;16", "LAB")
    # gray keeps lightness only; PQ spends its codes up to 10000 nits
    if name != "gray":
        assert np.abs(np.asarray(back).astype(int) - np.asarray(source)).max() < 1500, name


@pytest.mark.parametrize("primaries", PRIMARIES)
def test_every_named_primaries(primaries: Any):
    profile = gambaran.Profile.rgb(primaries)
    assert profile.primaries is not None and profile.white_point is not None
    assert rgb_image().icc_transform(profile).mode == "RGB"


@pytest.mark.parametrize("transfer", TRANSFERS)
def test_every_named_transfer(transfer: Any):
    profile = gambaran.Profile.rgb("bt2020", transfer=transfer)
    assert profile.cicp is not None and profile.cicp[0] == 9
    # several names share a curve and so a code point apiece
    assert gambaran.Profile(profile.tobytes()).cicp == profile.cicp
    assert gambaran.Profile.from_cicp(*profile.cicp).primaries == profile.primaries
    assert rgb_image().icc_transform(profile).mode == "RGB"


def test_colour_codes_stay_only_while_they_are_true():
    srgb = gambaran.Profile("srgb")
    assert srgb.cicp == (1, 13)
    assert srgb.replace(transfer="pq").cicp == (1, 16)
    assert srgb.replace(primaries="bt2020").cicp == (9, 13)
    assert srgb.replace(transfer=2.2).cicp is None
    assert srgb.replace(white_point="d50").cicp is None
    assert gambaran.Profile.rgb("adobe-rgb").cicp is None


def test_each_channel_can_have_its_own_curve():
    profile = gambaran.Profile.rgb("srgb", transfers=(1.0, "srgb", 2.4))
    assert profile.transfers == (1.0, "srgb", 2.4) and profile.transfer is None
    source = image_of(np.full((2, 2, 3), 128, np.uint8))
    red, green, blue = np.asarray(source.icc_transform(profile))[0, 0].astype(int)
    assert red < blue and abs(green - 128) <= 1
    assert against_lcms(rgb_image(64, 64), profile) <= 4


@pytest.mark.parametrize("bit_depth", [8, 10, 12, 16, 32])
def test_a_transform_is_reused_and_matches_icc_transform(bit_depth: Any):
    transform = gambaran.Transform("srgb", "display-p3", intent="perceptual")
    for size in ((16, 8), (5, 3)):
        source = rgb_image(*size).convert("RGBA", bit_depth=bit_depth)
        out = transform.apply(source)
        expected = source.icc_transform("display-p3", intent="perceptual", input_profile="srgb")
        assert np.array_equal(np.asarray(out), np.asarray(expected))
        assert out.icc_profile == transform.target.tobytes()
    assert transform.source.description == "sRGB IEC61966-2.1"


def test_a_transform_ignores_what_the_image_says():
    tagged = rgb_image().with_profile("display-p3")
    out = gambaran.Transform("srgb", "srgb").apply(tagged)
    assert np.abs(np.asarray(out).astype(int) - np.asarray(tagged)).max() <= 1
    with pytest.raises(gambaran.DecodeError, match="are not"):
        gambaran.Transform("gray", "srgb").apply(tagged)


@pytest.mark.parametrize("interpolation", ["linear", "tetrahedral", "pyramid", "prism"])
@pytest.mark.parametrize("intent", ["perceptual", "relative", "saturation", "absolute"])
def test_every_option(intent: Any, interpolation: Any):
    source = rgb_image()
    for flags in ({}, {"high_precision": True, "fixed_point": False, "use_cicp": False, "extended_range": True}):
        options: Any = {"intent": intent, "interpolation": interpolation, "black_point_compensation": True, **flags}
        out = gambaran.Transform("srgb", "srgb", **options).apply(source)
        assert np.abs(np.asarray(out).astype(int) - np.asarray(source)).max() <= 2


def test_lab_and_xyz_are_modes():
    source = image_of(np.array([[[255, 255, 255, 9], [255, 0, 0, 200]]], np.uint8))
    lab = source.icc_transform("lab")
    assert (lab.mode, lab.hasalpha(), np.asarray(lab)[0, 0].tolist()) == ("LABA", True, [255, 128, 128, 9])
    assert np.abs(np.asarray(lab)[0, 1].astype(int) - (138, 209, 198, 200)).max() <= 2
    assert lab.resize((1, 1), linear=True).mode == "LABA"
    assert lab.thumbnail((1, 1)).mode == "RGBA"
    with pytest.raises(gambaran.DecodeError, match="icc_transform"):
        lab.convert("RGB")
    with pytest.raises(gambaran.DecodeError, match="input_profile"):
        lab.with_profile(None).icc_transform("srgb")


@pytest.mark.skipif(not (SYSTEM_PROFILES / "Generic XYZ Profile.icc").exists(), reason="no XYZ profile")
def test_xyz_round_trip():
    xyz = (SYSTEM_PROFILES / "Generic XYZ Profile.icc").read_bytes()
    source = rgb_image(64, 64).convert("RGB", bit_depth=16)
    there = source.icc_transform(xyz)
    assert there.mode == "XYZ"
    assert np.abs(np.asarray(there.icc_transform("srgb")).astype(int) - np.asarray(source)).max() < 300


@needs_cmyk
@pytest.mark.parametrize("bpc", [False, True])
def test_black_point_compensation_follows_lcms(bpc: bool):
    cmyk = (SYSTEM_PROFILES / "Generic CMYK Profile.icc").read_bytes()
    srgb = gambaran.Profile("srgb").tobytes()
    flags = ImageCms.Flags.BLACKPOINTCOMPENSATION if bpc else ImageCms.Flags.NONE

    def theirs(array: np.ndarray, source: bytes, target: bytes, modes: tuple[str, str]) -> np.ndarray:
        transform = ImageCms.buildTransform(
            lcms(source),
            lcms(target),
            *modes,
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            flags=flags,
        )
        return np.asarray(ImageCms.applyTransform(Image.fromarray(array, modes[0]), transform))

    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, 2)
    inks = image_of(ramp).icc_transform(cmyk, black_point_compensation=bpc)
    assert np.abs(np.asarray(inks).astype(int) - theirs(ramp, srgb, cmyk, ("RGB", "CMYK"))).max() <= 4
    back = inks.icc_transform("srgb", black_point_compensation=bpc)
    expected = theirs(np.asarray(inks), cmyk, srgb, ("CMYK", "RGB"))
    assert np.abs(np.asarray(back).astype(int) - expected).max() <= 3


@needs_cmyk
def test_pairs_moxcms_cannot_join_meet_in_the_middle():
    cmyk = (SYSTEM_PROFILES / "Generic CMYK Profile.icc").read_bytes()
    inks = rgb_image().icc_transform(cmyk)
    for target, mode in (("gray", "L"), (cmyk, "CMYK"), ("lab", "LAB")):
        for bpc in (False, True):
            assert inks.icc_transform(target, black_point_compensation=bpc).mode == mode
    assert rgb_image().convert("L").icc_transform(cmyk).mode == "CMYK"


def test_hasalpha():
    source = rgb_image()
    assert not source.hasalpha()
    for name in MODES:
        mode: Any = name
        assert source.convert(mode).hasalpha() == mode.endswith("A"), mode
    assert gambaran.open(FIXTURES / "alpha-rgba8.png").hasalpha()


def test_cmyk_without_a_profile_needs_one_named():
    with pytest.raises(gambaran.DecodeError, match="input_profile"):
        gambaran.open(FIXTURES / "tiff-cmyk8.tiff").icc_transform("srgb")


def test_bytes_and_paths_give_the_same_pixels():
    path = FIXTURES / "avif-yuv420p.avif"
    assert gambaran.open(path.read_bytes()).tobytes() == gambaran.open(path).tobytes()


def test_high_bit_depth_is_16_bit_with_the_value_low():
    image = gambaran.open(FIXTURES / "heic-yuv420p12.heic")
    pixels = np.asarray(image.planes[0])
    assert (image.mode, image.bit_depth, pixels.dtype) == ("YUV", 12, np.uint16)
    assert 255 < pixels.max() < 4096


def test_animation_frames():
    image = gambaran.open(FIXTURES / "animation.avif")
    assert image.is_animated
    assert image.convert().mode == "RGBA"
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


def test_rotated_lossy_webp_keeps_its_alpha_plane():
    exif = Image.Exif()
    exif[0x0112] = 6
    data = BytesIO()
    Image.new("RGBA", (16, 8), (10, 200, 30, 90)).save(data, "webp", quality=100, exif=exif)
    image = gambaran.open(data.getvalue())
    assert (image.mode, image.size) == ("YUVA", (8, 16))
    assert np.array_equal(np.asarray(image.planes[3]), np.full((16, 8), 90, np.uint8))


def test_errors():
    with pytest.raises(OSError):
        gambaran.open(FIXTURES / "does-not-exist.png")
    with pytest.raises(gambaran.DecodeError):
        gambaran.open(b"not an image at all")
    with pytest.raises(TypeError):
        gambaran.open(1)  # type: ignore[arg-type]


@pytest.mark.parametrize(("unit", "dpi"), [(1, 300.0), (2, 762.0), (0, None)])
def test_jpeg_density_from_the_jfif_header(unit: int, dpi: float | None):
    buffer = BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "JPEG", dpi=(300, 300))
    data = bytearray(buffer.getvalue())
    data[13] = unit
    assert gambaran.open(bytes(data)).dpi == (dpi and (dpi, dpi))
