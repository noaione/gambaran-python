from __future__ import annotations

import os
from collections.abc import Buffer, Sequence
from typing import Any, Literal, final

Kernel = Literal[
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
ProfileName = Literal[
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

__version__: str

WhitePoint = Literal["d65", "d50"] | tuple[float, float]
Primaries = (
    Literal[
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
    | tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
)
Transfer = (
    Literal[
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
    | float
    | Sequence[float]
)
Intent = Literal["perceptual", "relative", "saturation", "absolute"]
Interpolation = Literal["linear", "tetrahedral", "pyramid", "prism"]

class Profile:
    def __new__(cls, source: ProfileName | Buffer | Profile) -> Profile: ...
    @staticmethod
    def rgb(
        primaries: Primaries,
        *,
        white_point: WhitePoint | None = None,
        transfer: Transfer | None = None,
        transfers: tuple[Transfer, Transfer, Transfer] | None = None,
        description: str | None = None,
        copyright: str | None = None,
    ) -> Profile: ...
    @staticmethod
    def gray(
        transfer: Transfer | None = None,
        *,
        white_point: WhitePoint | None = None,
        description: str | None = None,
        copyright: str | None = None,
    ) -> Profile: ...
    @staticmethod
    def from_cicp(primaries: int, transfer: int) -> Profile: ...
    def replace(
        self,
        *,
        primaries: Primaries | None = None,
        white_point: WhitePoint | None = None,
        transfer: Transfer | None = None,
        transfers: tuple[Transfer, Transfer, Transfer] | None = None,
        description: str | None = None,
        copyright: str | None = None,
    ) -> Profile: ...
    @property
    def color_space(self) -> str: ...
    @property
    def description(self) -> str | None: ...
    @property
    def copyright(self) -> str | None: ...
    @property
    def primaries(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None: ...
    @property
    def white_point(self) -> tuple[float, float] | None: ...
    @property
    def transfer(self) -> str | float | tuple[float, ...] | list[float] | None: ...
    @property
    def transfers(self) -> tuple[object, object, object] | None: ...
    @property
    def cicp(self) -> tuple[int, int] | None: ...
    def tobytes(self) -> bytes: ...
    def __bytes__(self) -> bytes: ...

class Transform:
    def __new__(
        cls,
        source: ProfileName | Buffer | Profile,
        target: ProfileName | Buffer | Profile,
        *,
        intent: Intent = "relative",
        black_point_compensation: bool = False,
        interpolation: Interpolation = "tetrahedral",
        high_precision: bool = False,
        fixed_point: bool = True,
        use_cicp: bool = True,
        extended_range: bool = False,
    ) -> Transform: ...
    def apply(self, image: Image) -> Image: ...
    @property
    def source(self) -> Profile: ...
    @property
    def target(self) -> Profile: ...

Mode = Literal["L", "LA", "F", "RGB", "RGBA", "P", "CMYK", "CMYKA", "LAB", "LABA", "XYZ", "XYZA"]
Color = float | Sequence[float]

class DecodeError(Exception):
    """Raised when an image cannot be read or decoded."""

@final
class Plane(Buffer):
    """One read-only array of decoded samples: a plane or a palette."""

    def __buffer__(self, flags: int, /) -> memoryview: ...

@final
class Image(Buffer):
    """An opened image or one frame of it, in the layout its file holds.

    Supports the buffer protocol (read-only, HxWxC) except for YUV, which is planar.
    """

    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def size(self) -> tuple[int, int]: ...
    @property
    def mode(self) -> Literal["L", "LA", "F", "RGB", "RGBA", "P", "CMYK", "CMYKA", "YUV", "YUVA"]: ...
    @property
    def channels(self) -> int: ...
    @property
    def subsampling(self) -> Literal["4:2:0", "4:2:2", "4:4:0", "4:4:4"] | None: ...
    @property
    def cicp(self) -> tuple[int, int, int, bool] | None: ...
    @property
    def bit_depth(self) -> int: ...
    @property
    def is_float(self) -> bool: ...
    @property
    def icc_profile(self) -> bytes | None: ...
    @property
    def profile(self) -> Profile | None: ...
    def with_profile(self, profile: ProfileName | Buffer | Profile | None) -> Image: ...
    @property
    def exif(self) -> bytes | None: ...
    @property
    def dpi(self) -> tuple[float, float] | None: ...
    @property
    def orientation(self) -> int: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def is_animated(self) -> bool: ...
    @property
    def loop_count(self) -> int | None: ...
    @property
    def duration(self) -> float | None: ...
    @property
    def planes(self) -> tuple[Plane, ...]: ...
    @property
    def palette(self) -> Plane | None: ...
    def frame(self, index: int) -> Image: ...
    def resize(
        self,
        size: tuple[int, int] | None = None,
        kernel: Kernel = "lanczos3",
        *,
        scale: float | tuple[float, float] | None = None,
        linear: bool = False,
    ) -> Image: ...
    def thumbnail(
        self,
        size: tuple[int, int],
        *,
        kernel: Kernel = "lanczos3",
        crop: bool = False,
        linear: bool = False,
    ) -> Image: ...
    def icc_transform(
        self,
        profile: ProfileName | Buffer | Profile,
        *,
        intent: Intent = "relative",
        input_profile: ProfileName | Buffer | Profile | None = None,
        black_point_compensation: bool = False,
        interpolation: Interpolation = "tetrahedral",
        high_precision: bool = False,
        fixed_point: bool = True,
        use_cicp: bool = True,
        extended_range: bool = False,
    ) -> Image: ...
    def hasalpha(self) -> bool: ...
    def crop(self, box: tuple[int, int, int, int]) -> Image: ...
    def rot(self, angle: int) -> Image: ...
    def flip(self, direction: Literal["horizontal", "vertical"]) -> Image: ...
    def lut(self, table: Buffer | Sequence[float]) -> Image: ...
    def histogram(self) -> list[int]: ...
    def extrema(self) -> tuple[Any, ...]: ...
    def channel(self, channel: int | str) -> Image: ...
    def median(self, size: int = 3) -> Image: ...
    def tonemap(
        self,
        profile: Profile | str | Buffer | None = None,
        *,
        method: Literal[
            "bt2408",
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
            "agx-custom",
            "clamp",
        ] = "bt2408",
        content_peak: float | None = None,
        display_peak: float = 203.0,
        space: Literal["rgb", "yrg", "jzazbz"] = "rgb",
        exposure: float = 1.0,
        look: dict[str, float | tuple[float, float, float]] | None = None,
        input_profile: Profile | str | Buffer | None = None,
    ) -> Image: ...
    @property
    def content_peak(self) -> float | None: ...
    @property
    def gain_map(self) -> GainMap | None: ...
    def apply_gain_map(self, headroom: float | None = None) -> Image: ...
    def quantize(
        self,
        palette: Image | Buffer | Sequence[int] | Sequence[Sequence[int]] | None = None,
        *,
        colors: int | None = None,
        dither: Literal["floyd-steinberg"] | None = "floyd-steinberg",
    ) -> Image: ...
    @property
    def palette_bit_depth(self) -> int | None: ...
    def flatten(self, background: Color | None = None) -> Image: ...
    def paste(self, other: Image, position: tuple[int, int] = (0, 0), *, mask: Image | None = None) -> Image: ...
    def embed(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        *,
        extend: Literal["black", "white", "background", "copy", "repeat", "mirror"] | None = None,
        background: Color | None = None,
    ) -> Image: ...
    def convert(
        self,
        mode: Literal["L", "LA", "F", "RGB", "RGBA", "CMYK", "CMYKA", "YUV", "YUVA"] | None = None,
        *,
        bit_depth: Literal[8, 10, 12, 16, 32] | None = None,
        subsampling: Literal["4:2:0", "4:2:2", "4:4:4"] | None = None,
        matrix: Literal["bt601", "bt709", "bt2020"] | None = None,
        full_range: bool | None = None,
        weights: tuple[float, float, float] | None = None,
    ) -> Image: ...
    def load(self) -> Image: ...
    def tobytes(self) -> bytes: ...
    def __buffer__(self, flags: int, /) -> memoryview: ...

@final
class GainMap:
    @property
    def image(self) -> Image: ...
    @property
    def min(self) -> tuple[float, float, float]: ...
    @property
    def max(self) -> tuple[float, float, float]: ...
    @property
    def gamma(self) -> tuple[float, float, float]: ...
    @property
    def offset_base(self) -> tuple[float, float, float]: ...
    @property
    def offset_alternate(self) -> tuple[float, float, float]: ...
    @property
    def headroom_base(self) -> float: ...
    @property
    def headroom_alternate(self) -> float: ...
    @property
    def use_base_colour(self) -> bool: ...

def open(
    source: str | os.PathLike[str] | Buffer,
    *,
    apply_orientation: bool = True,
    threads: int = -1,
    max_pixels: int | None = None,
    allow_truncated: bool = False,
) -> Image: ...
def from_array(
    array: Buffer,
    mode: Mode | None = None,
    *,
    bit_depth: Literal[8, 10, 12, 16, 32] | None = None,
    palette: Buffer | None = None,
    profile: ProfileName | Buffer | Profile | None = None,
    threads: int = -1,
) -> Image: ...
def new(
    mode: Mode,
    size: tuple[int, int],
    color: Color | None = None,
    *,
    bit_depth: Literal[8, 10, 12, 16, 32] = 8,
    profile: ProfileName | Buffer | Profile | None = None,
    threads: int = -1,
) -> Image: ...
def merge(images: Sequence[Image], mode: Mode) -> Image: ...
def join(
    images: Sequence[Image],
    direction: Literal["horizontal", "vertical"] = "horizontal",
    *,
    background: Color | None = None,
) -> Image: ...
