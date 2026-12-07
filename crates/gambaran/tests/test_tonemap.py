import struct
import zlib
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"
M1, M2 = 0.1593017578125, 78.84375
C1, C2, C3 = 0.8359375, 18.8515625, 18.6875


def pq(nits: Any) -> Any:
    power = np.power(np.clip(np.asarray(nits, float) / 10000, 0, 1), M1)
    return np.power((C1 + C2 * power) / (1 + C3 * power), M2)


def pq_nits(coded: Any) -> Any:
    power = np.power(coded, 1 / M2)
    return np.power(np.maximum(power - C1, 0) / (C2 - C3 * power), 1 / M1) * 10000


def bt2408(nits: Any, content: float, display: float = 203) -> Any:
    """The EETF of ITU-R BT.2408 annex 5, with black at zero, as 8-bit sRGB."""
    top = pq(content)
    value = np.minimum(pq(nits) / top, 1)
    peak = pq(display) / top
    knee = 1.5 * peak - 0.5
    t = (value - knee) / (1 - knee)
    spline = (2 * t**3 - 3 * t**2 + 1) * knee + (t**3 - 2 * t**2 + t) * (1 - knee) + (-2 * t**3 + 3 * t**2) * peak
    light = pq_nits(np.where(value < knee, value, spline) * top) / display
    return srgb(np.minimum(light, 1))


def srgb(light: Any) -> Any:
    curve = 1.055 * np.power(light, 1 / 2.4) - 0.055
    return np.round(np.where(light <= 0.0031308, light * 12.92, curve) * 255)


def gray_row(values: Any, depth: int) -> gambaran.Image:
    top = (1 << depth) - 1
    coded = np.round(np.asarray(values) * top)
    dtype = np.uint8 if depth == 8 else np.uint16
    array = np.dstack([coded[None, :].astype(dtype)] * 3)
    depths: Any = depth
    return gambaran.from_array(array, bit_depth=depths)


def eight_bit(image: gambaran.Image) -> Any:
    return np.asarray(image.convert(bit_depth=8)).astype(int)


NITS = [0, 1, 10, 50, 100, 203, 400, 700, 1000, 4000]


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("content", [1000, 4000])
def test_pq_matches_bt2408(depth: int, content: float):
    image = gray_row(pq(NITS), depth)
    out = image.tonemap(input_profile="bt2020-pq", content_peak=content)
    assert (out.mode, out.bit_depth) == ("RGB", depth)
    result = eight_bit(out)[0]
    assert np.ptp(result, axis=1).max() == 0, "neutral gray stays neutral"
    # What the input depth could say, not what was asked of it.
    stored = pq_nits(np.round(pq(NITS) * ((1 << depth) - 1)) / ((1 << depth) - 1))
    assert np.abs(result[:, 0] - bt2408(stored, content)).max() <= 1


def test_hlg_matches_bt2408():
    signal = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    scene = np.where(
        signal <= 0.5,
        signal**2 / 3,
        (np.exp((signal - 0.55991073) / 0.17883277) + 0.28466892) / 12,
    )
    nits = 1000 * scene**1.2
    out = gray_row(signal, 16).tonemap(input_profile="bt2020-hlg")
    assert np.abs(eight_bit(out)[0, :, 0] - bt2408(nits, 1000)).max() <= 1


def test_float_is_light_with_one_at_sdr_white():
    light = np.array([0.0, 0.05, 0.5, 1.0, 4.0], np.float32)
    image = gambaran.from_array(np.dstack([light[None, :]] * 3))
    out = image.tonemap(content_peak=1000)
    assert out.bit_depth == 16
    assert np.abs(eight_bit(out)[0, :, 0] - bt2408(light * 203, 1000)).max() <= 1


def test_wide_gamut_is_converted():
    red = np.array([[[pq(100), 0, 0]]])
    image = gambaran.from_array(np.round(red * 65535).astype(np.uint16), bit_depth=16)
    out = eight_bit(image.tonemap(input_profile="bt2020-pq", method="clamp"))[0, 0]
    # BT.2020 red is outside sRGB: the rest clips to zero.
    assert abs(out[0] - srgb(1.6605 * 100 / 203)) <= 1
    assert out[1:].tolist() == [0, 0]


@pytest.mark.parametrize("name", ["pq.avif", "pq.heic", "pq.jxl"])
def test_files_that_say_they_are_pq(name: str):
    image = gambaran.open(FIXTURES / name)
    peak = image.content_peak
    assert peak is not None
    assert peak == (10000 if name.endswith("jxl") else 800)
    out = image.tonemap()
    patches = eight_bit(out)[0, 8::16]
    expected = bt2408([10, 100, 203, 1000], peak)
    # The patches were written in 8-bit PQ.
    assert np.abs(patches - expected[:, None]).max() <= 2, patches.tolist()
    assert out.icc_profile is not None


def with_chunks(data: bytes, *chunks: tuple[bytes, bytes]) -> bytes:
    made = b"".join(
        struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body)) for kind, body in chunks
    )
    # After the signature and IHDR.
    return data[:33] + made + data[33:]


def test_png_states_pq_and_its_light_level():
    data = BytesIO()
    value = round(float(pq(100)) * 255)
    Image.new("RGB", (4, 4), (value, value, value)).save(data, "png")
    tagged = with_chunks(
        data.getvalue(),
        (b"cICP", bytes([9, 16, 0, 1])),
        (b"cLLI", struct.pack(">II", 600 * 10000, 100 * 10000)),
    )
    image = gambaran.open(tagged)
    assert image.content_peak == 600
    assert abs(eight_bit(image.tonemap())[0, 0, 0] - bt2408(pq_nits(value / 255), 600)) <= 1


@pytest.mark.parametrize(
    "method",
    [
        "reinhard",
        "reinhard-tuned",
        "reinhard-extended",
        "reinhard-jodie",
        "filmic",
        "filmic-spline",
        "aces",
        "agx",
        "agx-punchy",
        "agx-golden",
        "clamp",
    ],
)
def test_every_method_keeps_order(method: Any):
    rgba = np.dstack([np.round(pq(NITS) * 65535).astype(np.uint16)[None, :]] * 4)
    image = gambaran.from_array(rgba, bit_depth=16)
    out = image.tonemap(input_profile="bt2020-pq", method=method)
    result = np.asarray(out)[0]
    assert np.all(np.diff(result[:, 0].astype(int)) >= 0)
    np.testing.assert_array_equal(result[:, 3], rgba[0, :, 3])


def test_refusals():
    sdr = gambaran.new("RGB", (2, 2))
    with pytest.raises(gambaran.DecodeError, match="not PQ or HLG"):
        sdr.tonemap()
    hdr = gray_row(pq(NITS), 16)
    with pytest.raises(gambaran.DecodeError, match="unknown"):
        hdr.tonemap(input_profile="bt2020-pq", method="magic")  # pyrefly: ignore
    with pytest.raises(ValueError, match="positive"):
        hdr.tonemap(input_profile="bt2020-pq", content_peak=0)
    with pytest.raises(ValueError, match="RGB"):
        hdr.tonemap("gray", input_profile="bt2020-pq")


@pytest.mark.parametrize("space", ["rgb", "yrg", "jzazbz"])
@pytest.mark.parametrize("depth", [8, 10, 16])
def test_every_space_maps_gray_the_same(space: Any, depth: int):
    out = gray_row(pq(NITS), depth).tonemap(input_profile="bt2020-pq", space=space)
    assert out.bit_depth == depth
    result = eight_bit(out)[0]
    assert np.ptp(result, axis=1).max() <= 1
    stored = pq_nits(np.round(pq(NITS) * ((1 << depth) - 1)) / ((1 << depth) - 1))
    assert np.abs(result[:, 1] - bt2408(stored, 1000)).max() <= 1


def test_spaces_treat_colour_differently():
    nits = np.array([[(300.0, 60.0, 20.0)]])
    image = gambaran.from_array(np.round(pq(nits) * 65535).astype(np.uint16))

    def light(space: Any) -> Any:
        out = image.tonemap("bt2020", input_profile="bt2020-pq", method="reinhard", space=space)
        coded = np.asarray(out)[0, 0] / 65535
        # The BT.2020 curve.
        return np.where(coded < 0.0812, coded / 4.5, ((coded + 0.099) / 1.099) ** (1 / 0.45))

    # Mapping luminance alone keeps the ratios between the channels.
    np.testing.assert_allclose(light("yrg") / light("yrg")[0], [1, 0.2, 1 / 15], rtol=0.02)
    # Mapping each channel pulls them together.
    assert light("rgb")[1] / light("rgb")[0] > 0.25
    perceived = light("jzazbz")
    assert perceived[0] > perceived[1] > perceived[2]


def test_custom_agx_look():
    colour = np.round(pq([[(300.0, 60.0, 20.0), (20.0, 90.0, 500.0)]]) * 65535)
    image = gambaran.from_array(colour.astype(np.uint16))

    def mapped(method: Any, **options: Any) -> Any:
        out = image.tonemap(input_profile="bt2020-pq", method=method, **options)
        return np.asarray(out).astype(int)

    # The presets are fixed looks, so naming their numbers must give them back.
    presets: dict[str, dict[str, Any]] = {
        "agx": {},
        "agx-punchy": {"saturation": 1.4},
        "agx-golden": {"slope": (1.0, 0.9, 0.5), "power": 0.8, "saturation": 1.2},
    }
    for name, look in presets.items():
        np.testing.assert_array_equal(mapped("agx-custom", look=look), mapped(name))
    punchy = mapped("agx-punchy")
    lifted = mapped("agx-custom", look={"offset": (0.2, 0.0, 0.0)})
    assert np.all(lifted[..., 0] > mapped("agx")[..., 0])
    dim = mapped("agx-custom", look={"slope": (0.5, 0.5, 0.5)})
    assert np.all(dim <= mapped("agx-custom", look={}))
    assert not np.array_equal(dim, punchy)


def test_space_and_look_refusals():
    image = gray_row(pq(NITS), 16)

    def refused(match: str, **options: Any):
        with pytest.raises((ValueError, gambaran.DecodeError), match=match):
            image.tonemap(input_profile="bt2020-pq", **options)

    refused("unknown space", space="lab")
    refused("look is for", look={"slope": 2})
    refused("needs a look", method="agx-custom")
    refused("unknown look key", method="agx-custom", look={"hue": 1})


@pytest.mark.parametrize(
    ("space", "expected"),
    [
        ("yrg", [[255, 0, 65], [0, 246, 22], [49, 82, 255], [255, 166, 55]]),
        ("jzazbz", [[255, 55, 79], [0, 255, 67], [54, 95, 255], [255, 188, 106]]),
    ],
)
def test_colours_match_an_independent_implementation(space: Any, expected: Any):
    # Worked out with colour-science: reinhard on BT.2020 PQ, shown as sRGB.
    nits = [[(400.0, 40.0, 40.0), (40.0, 400.0, 40.0), (40.0, 40.0, 400.0), (900.0, 500.0, 100.0)]]
    image = gambaran.from_array(np.round(pq(nits) * 65535).astype(np.uint16))
    out = image.tonemap(input_profile="bt2020-pq", method="reinhard", space=space)
    assert np.abs(eight_bit(out)[0] - np.array(expected)).max() <= 1
