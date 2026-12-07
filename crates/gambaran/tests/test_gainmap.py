import struct
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import gambaran

FIXTURES = Path(__file__).parents[3] / "tests" / "fixtures"
# The top half of every fixture is a gray ramp from black to 4x SDR white.
RAMP = np.linspace(0, 4, 64)


def row(image: gambaran.Image, y: int = 8) -> Any:
    return np.asarray(image)[y, :, 0].astype(float)


@pytest.mark.parametrize("name", ["gain.jpg", "gain.avif", "gain.heic", "gain.jxl"])
def test_every_container_rebuilds_the_hdr_picture(name: str):
    image = gambaran.open(FIXTURES / name)
    gain = image.gain_map
    assert gain is not None
    assert gain.image.size == (64, 64)
    assert gain.headroom_base == 0
    assert gain.headroom_alternate > 1.5

    hdr = image.apply_gain_map()
    assert (hdr.mode, hdr.bit_depth, hdr.size) == ("RGB", 32, (64, 64))
    assert hdr.icc_profile is not None
    # Below the headroom of the fixture that stops lowest.
    np.testing.assert_allclose(row(hdr)[:56], RAMP[:56], atol=0.08)
    # On an SDR display the picture is what it always was, in light.
    sdr = row(image.apply_gain_map(1.0))
    coded = row(image.convert("RGB")) / 255
    light = np.where(coded <= 0.04045, coded / 12.92, ((coded + 0.055) / 1.055) ** 2.4)
    np.testing.assert_allclose(sdr, light, atol=0.005)
    # Part of the way is part of the boost.
    half = row(image.apply_gain_map(2.0))
    assert np.all(half[24:] > sdr[24:])
    assert np.all(half[24:] < row(hdr)[24:])


@pytest.mark.parametrize(
    ("name", "from_srgb"),
    [
        # Named by a colour encoding: BT.2020.
        (
            "gain-cicp.jxl",
            [[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]],
        ),
        # By a compressed ICC profile: Display P3.
        (
            "gain-icc.jxl",
            [[0.8225, 0.1775, 0.0], [0.0332, 0.9668, 0.0], [0.0171, 0.0724, 0.9105]],
        ),
    ],
)
def test_maps_in_the_alternate_colours(name: str, from_srgb: list[list[float]]):
    image = gambaran.open(FIXTURES / name)
    found = image.gain_map
    assert found is not None
    assert not found.use_base_colour
    own = np.asarray(gambaran.open(FIXTURES / "gain.jxl").apply_gain_map())
    moved = np.asarray(image.apply_gain_map())
    np.testing.assert_allclose(moved, own @ np.array(from_srgb).T, atol=0.005)


def test_the_result_can_be_tone_mapped():
    hdr = gambaran.open(FIXTURES / "gain.avif").apply_gain_map()
    out = hdr.tonemap(content_peak=4 * 203)
    assert (out.mode, out.bit_depth) == ("RGB", 16)
    assert np.all(np.diff(np.asarray(out)[8, :, 0].astype(int)) >= -256)


def segment(marker: int, body: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


def ultra_hdr_xmp(base: Image.Image, gain: Image.Image, **save: Any) -> bytes:
    """The first Ultra HDR layout: a multi-picture index and XMP on the map."""
    first, second = BytesIO(), BytesIO()
    base.save(first, "jpeg", quality=100, subsampling=0, **save)
    gain.save(second, "jpeg", quality=100)
    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description hdrgm:Version="1.0" '
        b'hdrgm:GainMapMax="2" hdrgm:OffsetSDR="0" hdrgm:OffsetHDR="0" '
        b'hdrgm:HDRCapacityMax="2"/></x:xmpmeta>'
    )
    packet = segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0" + xmp)
    map_file = second.getvalue()[:2] + packet + second.getvalue()[2:]
    main = first.getvalue()

    def index(size: int, offset: int) -> bytes:
        # One tag, the list of both pictures, right after the directory.
        header = struct.pack(">2sHIH", b"MM", 42, 8, 1)
        entry = struct.pack(">HHII", 0xB002, 7, 32, 26)
        pictures = struct.pack(">IIIHH", 0x030000, len(main), 0, 0, 0)
        pictures += struct.pack(">IIIHH", 0, size, offset, 0, 0)
        return segment(0xE2, b"MPF\0" + header + entry + bytes(4) + pictures)

    length = len(index(0, 0))
    # Offsets count from the TIFF header, eight bytes into the segment.
    offset = len(main) + length - (2 + 8)
    return main[:2] + index(len(map_file), offset) + main[2:] + map_file


def test_xmp_gain_map():
    base = Image.new("RGB", (32, 16), (255, 255, 255))
    gain = Image.new("L", (16, 8), 255)
    gain.paste(0, (0, 0, 8, 8))
    image = gambaran.open(ultra_hdr_xmp(base, gain))
    found = image.gain_map
    assert found is not None
    assert (found.max, found.min, found.headroom_alternate) == ((2, 2, 2), (0, 0, 0), 2)
    out = row(image.apply_gain_map())
    # No boost on the left, two stops on the right.
    np.testing.assert_allclose(out[:12], 1, atol=0.02)
    np.testing.assert_allclose(out[-12:], 4, atol=0.08)


def test_the_map_turns_with_the_picture():
    base = Image.new("RGB", (32, 16), (255, 255, 255))
    gain = Image.new("L", (16, 8), 255)
    gain.paste(0, (0, 0, 8, 8))
    exif = Image.Exif()
    exif[0x0112] = 6
    image = gambaran.open(ultra_hdr_xmp(base, gain, exif=exif))
    assert image.size == (16, 32)
    found = image.gain_map
    assert found is not None
    assert found.image.size == (8, 16)
    out = np.asarray(image.apply_gain_map())[..., 0]
    # Turned a quarter to the right, the dim half is at the top.
    np.testing.assert_allclose(out[:12], 1, atol=0.02)
    np.testing.assert_allclose(out[-12:], 4, atol=0.08)


def test_no_gain_map():
    data = BytesIO()
    Image.new("RGB", (4, 4)).save(data, "jpeg")
    image = gambaran.open(data.getvalue())
    assert image.gain_map is None
    assert gambaran.new("RGB", (4, 4)).gain_map is None
    with pytest.raises(ValueError, match="no gain map"):
        image.apply_gain_map()
    with pytest.raises(ValueError, match="headroom"):
        image.apply_gain_map(0.5)


def test_damaged_gain_maps_do_not_crash():
    for name in ["gain.jpg", "gain.avif", "gain.heic", "gain.jxl"]:
        data = (FIXTURES / name).read_bytes()
        rng = np.random.default_rng(len(data))
        for _ in range(150):
            damaged = bytearray(data)
            for at in rng.integers(12, len(data), 4):
                damaged[at] = int(rng.integers(0, 256))
            try:
                gambaran.open(bytes(damaged)).apply_gain_map()
            except (gambaran.DecodeError, ValueError):
                pass
