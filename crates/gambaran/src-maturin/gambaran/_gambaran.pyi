"""Native image decoding, conversion, resampling, colour management, and HDR mapping."""

from __future__ import annotations

import os
from collections.abc import Buffer, Sequence
from typing import Literal, final

# Resampling kernels exposed from pic-scale, plus exact area averaging and the
# ones pic-scale lacks, which are ours and follow ImageMagick's definitions.
# Notes:
# - `"sinc"`, `"sincfast"`, `"jinc"`, `"parzen"`, `"cosine"`, `"lanczossharp"` and
#   `"mks2021"` are ours, checked against ImageMagick 7.1.2. `"sincfast"` is
#   `"sinc"`: ImageMagick's polynomial stand-in agrees to a millionth. Taps past
#   an edge are dropped and the rest renormalised, as ImageMagick and Pillow do,
#   not repeated as pic-scale does.
# - `"area"` is our own exact premultiplied area average (pic-scale's `area`
#   spans twice the scale).
# - `"box"` is pic-scale's box filter, whose window spans twice the scale and
#   blurs more than Pillow's `BOX`.
# - `"linear"` aliases `"bilinear"`, and `"mitchell"` aliases `"mitchell-netravalli"`.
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
    "sinc",
    "sincfast",
    "jinc",
    "parzen",
    "cosine",
    "lanczossharp",
    "mks2021",
    "linear",
    "mitchell",
]

# Built-in ICC profile names accepted by `Profile`, `Transform`, `Image.icc_transform`,
# `Image.tonemap`, `Image.with_profile`, `from_array`, and `new`.
# Note: `"gray"` uses the sRGB transfer curve (not gamma 2.2) so gray and sRGB
# agree on encoded values. `"lab"` patches PCS to Lab (moxcms defaults to XYZ).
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

# CIE xy chromaticity or `"d65"` / `"d50"`. Valid xy satisfies x >= 0, y > 0, x + y <= 1.
WhitePoint = Literal["d65", "d50"] | tuple[float, float]

# Named colour gamut or `(red_xy, green_xy, blue_xy)` CIE xy pairs.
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

# Transfer curve: H.273 name, positive finite gamma, 1/3/4/5/7 ICC parametric
# terms, or 8..=65536 LUT samples in [0.0, 1.0].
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

Edge = Literal["clamp", "wrap", "reflect", "reflect101", "constant"]
BlurMethod = Literal["gaussian", "box", "stack"]
Intent = Literal["perceptual", "relative", "saturation", "absolute"]
Interpolation = Literal["linear", "tetrahedral", "pyramid", "prism"]

# Pixel modes supported by `from_array`, `new`, and `merge` (YUV is created via `Image.convert`).
Mode = Literal[
    "L",
    "I;16",
    "I;16S",
    "I;32",
    "I;32S",
    "F",
    "LA",
    "RGB",
    "RGBA",
    "P",
    "CMYK",
    "CMYKA",
    "LAB",
    "LABA",
    "XYZ",
    "XYZA",
]

# A scalar fills all colour channels (leaving alpha opaque, if present), or a
# sequence gives each colour channel (and optionally alpha) in sample units
# (0..255 for 8-bit, 0..(2**bit_depth - 1) for 10/12/16-bit, 0.0..1.0 for float).
Color = float | Sequence[float]

class Profile:
    """An immutable ICC colour profile that can be read, built, and modified."""

    def __new__(cls, source: ProfileName | Buffer | Profile) -> Profile:
        """Load a built-in profile by name, parse ICC bytes, or share a :class:`Profile`.

        Parameters
        ----------
        source: Union[ProfileName, Buffer, Profile]
            Built-in profile name, raw ICC profile bytes, or an existing :class:`Profile`.

        Returns
        -------
        :class:`Profile`
            The loaded ICC profile.

        Raises
        ------
        ValueError
            Unknown profile name or malformed ICC profile bytes.
        TypeError
            ``source`` is not a :class:`Profile`, :class:`str`, or :class:`Buffer`.
        """

    @staticmethod
    def rgb(
        primaries: Primaries,
        *,
        white_point: WhitePoint | None = None,
        transfer: Transfer | None = None,
        transfers: tuple[Transfer, Transfer, Transfer] | None = None,
        description: str | None = None,
        copyright: str | None = None,
    ) -> Profile:
        """Build a custom matrix/TRC RGB ICC profile.

        Parameters
        ----------
        primaries: Primaries
            Named gamut (e.g. ``"srgb"``, ``"bt2020"``) or ``(red, green, blue)`` xy pairs.
        white_point: Optional[WhitePoint]
            ``"d65"``, ``"d50"``, or an ``(x, y)`` chromaticity pair.
        transfer: Optional[Transfer]
            Shared transfer curve for all three channels. Defaults to ``"srgb"``
            when neither ``transfer`` nor ``transfers`` is given.
        transfers: Optional[Tuple[Transfer, Transfer, Transfer]]
            Separate ``(red, green, blue)`` transfer curves.
        description: Optional[str]
            Profile description tag. Defaults to ``"custom RGB"``.
        copyright: Optional[str]
            Profile copyright tag.

        Returns
        -------
        :class:`Profile`
            A newly encoded RGB ICC profile.

        Raises
        ------
        ValueError
            Invalid primaries/white point/curve, or both ``transfer`` and
            ``transfers`` were passed.

        Notes
        -----
        - Named ``primaries`` carry their own default white point when
          ``white_point=None``; raw ``(r, g, b)`` xy tuples default to ``"d65"``.
        - Numeric coordinates and curves are quantized to ICC 16-bit fixed point
          on encode, so reading properties back may show ~1e-4 rounding.
        """

    @staticmethod
    def gray(
        transfer: Transfer | None = None,
        *,
        white_point: WhitePoint | None = None,
        description: str | None = None,
        copyright: str | None = None,
    ) -> Profile:
        """Build a custom grayscale ICC profile.

        Parameters
        ----------
        transfer: Optional[Transfer]
            Grayscale transfer curve. Defaults to ``"srgb"``.
        white_point: Optional[WhitePoint]
            ``"d65"``, ``"d50"``, or an ``(x, y)`` pair. Defaults to D50.
        description: Optional[str]
            Profile description tag. Defaults to ``"custom gray"``.
        copyright: Optional[str]
            Profile copyright tag.

        Returns
        -------
        :class:`Profile`
            A newly encoded grayscale ICC profile.

        Raises
        ------
        ValueError
            Invalid ``white_point`` or ``transfer``.

        Notes
        -----
        ``white_point`` defaults to D50 (unlike :meth:`Profile.rgb` with raw
        primaries, which defaults to D65).
        """

    @staticmethod
    def from_cicp(primaries: int, transfer: int) -> Profile:
        """Build an RGB profile from H.273 / CICP integer codes.

        Parameters
        ----------
        primaries: int
            H.273 colour primaries code.
        transfer: int
            H.273 transfer characteristics code.

        Returns
        -------
        :class:`Profile`
            RGB ICC profile matching the given CICP codes.

        Raises
        ------
        ValueError
            ``primaries`` or ``transfer`` is unknown, unspecified (``2``), or
            unsupported by moxcms.
        """

    def replace(
        self,
        *,
        primaries: Primaries | None = None,
        white_point: WhitePoint | None = None,
        transfer: Transfer | None = None,
        transfers: tuple[Transfer, Transfer, Transfer] | None = None,
        description: str | None = None,
        copyright: str | None = None,
    ) -> Profile:
        """Return a new :class:`Profile` with the given fields replaced.

        Parameters
        ----------
        primaries: Optional[Primaries]
            Replacement RGB primaries.
        white_point: Optional[WhitePoint]
            Replacement media white point.
        transfer: Optional[Transfer]
            Replacement shared transfer curve.
        transfers: Optional[Tuple[Transfer, Transfer, Transfer]]
            Replacement per-channel ``(red, green, blue)`` transfer curves.
        description: Optional[str]
            Replacement profile description tag.
        copyright: Optional[str]
            Replacement profile copyright tag.

        Returns
        -------
        :class:`Profile`
            A newly encoded profile with the requested modifications.

        Raises
        ------
        ValueError
            Profile uses lookup tables or is not RGB/GRAY, both ``transfer`` and
            ``transfers`` were passed, ``primaries``/``transfers`` was passed
            for a gray profile, or any value is invalid.

        Notes
        -----
        - Lookup-table (LUT) profiles (e.g. CMYK/printer profiles) cannot be
          modified because moxcms cannot round-trip LUT profiles losslessly.
        - Preserves ``cicp`` only while both primaries and transfer remain named
          codes (and ``white_point`` is not overridden); otherwise clears ``cicp``.
        """

    @property
    def color_space(self) -> str:
        """Uppercase ICC data colour space (e.g. ``"RGB"``, ``"GRAY"``, ``"CMYK"``, ``"LAB"``, ``"XYZ"``).

        Returns
        -------
        :class:`str`
            The ICC colour space name.
        """

    @property
    def description(self) -> str | None:
        """Profile description text, if present.

        Returns
        -------
        Optional[str]
            Description string, or ``None``.
        """

    @property
    def copyright(self) -> str | None:
        """Profile copyright text, if present.

        Returns
        -------
        Optional[str]
            Copyright string, or ``None``.
        """

    @property
    def primaries(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
        """Un-adapted ``(red, green, blue)`` xy chromaticities rounded to 4 decimals.

        Returns
        -------
        Optional[Tuple[Tuple[float, float], ...]]
            Three ``(x, y)`` chromaticity pairs for red, green, and blue, or
            ``None`` for non-RGB or LUT-based profiles.
        """

    @property
    def white_point(self) -> tuple[float, float] | None:
        """Media white point xy chromaticity rounded to 4 decimals.

        Returns
        -------
        Optional[Tuple[float, float]]
            White point ``(x, y)`` pair, or ``None`` for spaces other than RGB and Gray.
        """

    @property
    def transfer(self) -> str | float | tuple[float, ...] | list[float] | None:
        """Shared transfer curve of the profile.

        Returns
        -------
        Optional[Union[str, float, Tuple[float, ...], List[float]]]
            Named transfer (e.g. ``"srgb"``), gamma ``float``, parametric terms
            tuple, or ``[0, 1]`` LUT list. Returns ``None`` for LUT-based
            profiles, non-RGB/Gray profiles, or RGB profiles whose R/G/B curves
            differ (use :attr:`transfers` instead).

        Notes
        -----
        A 1-entry LUT is returned as an 8.8 fixed-point gamma :class:`float`;
        an empty LUT returns ``1.0``.
        """

    @property
    def transfers(self) -> tuple[object, object, object] | None:
        """Per-channel ``(red, green, blue)`` transfer curves for non-LUT RGB profiles.

        Returns
        -------
        Optional[Tuple[object, object, object]]
            Per-channel curves, or ``None`` for non-RGB or LUT-based profiles.
        """

    @property
    def cicp(self) -> tuple[int, int] | None:
        """H.273 ``(primaries, transfer)`` codes carried by the profile, if any.

        Returns
        -------
        Optional[Tuple[int, int]]
            CICP primaries and transfer codes, or ``None``.
        """

    def tobytes(self) -> bytes:
        """Return the encoded ICC profile bytes.

        Returns
        -------
        :class:`bytes`
            Raw ICC profile bytes.
        """

    def __bytes__(self) -> bytes:
        """Return the encoded ICC profile bytes.

        Returns
        -------
        :class:`bytes`
            Raw ICC profile bytes.
        """

class Transform:
    """A pre-built ICC colour transform reused across many images."""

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
    ) -> Transform:
        """Build a colour transform from ``source`` to ``target``.

        Execution plans are compiled lazily per sample bit depth (8/10/12/16/32)
        and cached for reuse.

        Parameters
        ----------
        source: Union[ProfileName, Buffer, Profile]
            Source ICC profile.
        target: Union[ProfileName, Buffer, Profile]
            Target ICC profile.
        intent: Intent
            Rendering intent: ``"relative"``, ``"perceptual"``, ``"saturation"``,
            or ``"absolute"``.
        black_point_compensation: bool
            Scale linear light so source black maps to destination black.
        interpolation: Interpolation
            LUT interpolation method: ``"linear"``, ``"tetrahedral"``,
            ``"pyramid"``, or ``"prism"``.
        high_precision: bool
            Use higher-precision barycentric LUT weights.
        fixed_point: bool
            Prefer faster fixed-point math where supported.
        use_cicp: bool
            Let a profile's embedded CICP transfer override its TRC tag.
        extended_range: bool
            Preserve out-of-``[0, 1]`` float values between matrix profiles.

        Returns
        -------
        :class:`Transform`
            The reusable colour transform.

        Raises
        ------
        ValueError
            Unknown ``intent``/``interpolation``, invalid profile, or unsupported
            colour space (e.g. 5 or more inks).
        TypeError
            Invalid ``source`` or ``target`` type.

        Notes
        -----
        - ``black_point_compensation=True`` is ignored when ``intent="absolute"``.
          BPC scales linear light in float (meeting in ProPhoto gamma-1.8 D50
          when direct connection or curve scaling is unavailable, such as
          CMYK-to-CMYK or LUT profiles).
        - ``XYZ`` ColorSpace profiles automatically bypass ``fixed_point`` and
          use a linear matrix workaround to avoid coarse grid quantization.
        """

    def apply(self, image: Image) -> Image:
        """Transform ``image`` from :attr:`source` into :attr:`target`.

        Parameters
        ----------
        image: Image
            Image whose pixels will be transformed.

        Returns
        -------
        :class:`Image`
            New image in :attr:`target`'s colour space with ``icc_profile`` updated.

        Raises
        ------
        DecodeError
            ``image`` could not be decoded, its colour family does not match
            :attr:`source`, or the profile pair could not be joined.
        OSError
            File read failed during lazy decoding.

        Notes
        -----
        - Always interprets ``image``'s pixels as :attr:`source`, ignoring
          ``image.icc_profile`` and ``image.cicp``.
        - ``"YUV"`` and ``"P"`` images are expanded to RGB before transforming.
        - Alpha passes through untouched; bit depth is preserved.
        - Does not perform HDR tone mapping (use :meth:`Image.tonemap`).
        """

    @property
    def source(self) -> Profile:
        """Source ICC profile.

        Returns
        -------
        :class:`Profile`
            The transform's source profile.
        """

    @property
    def target(self) -> Profile:
        """Target ICC profile.

        Returns
        -------
        :class:`Profile`
            The transform's target profile.
        """

class DecodeError(Exception):
    """Raised when an image cannot be read or decoded, or exceeds ``max_pixels``.

    Notes
    -----
    Filesystem failures (such as a missing file or permission error) raise
    ``OSError`` instead.
    """

@final
class Plane(Buffer):
    """One read-only array of decoded samples: an image plane or a palette.

    Notes
    -----
    Supports the zero-copy read-only buffer protocol:
    - Single-channel planes (and ``"P"`` index planes) export 2D ``(height, width)``.
    - Multi-channel planes export 3D ``(height, width, channels)``.
    - Palettes export 2D ``(entries, 3)`` or ``(entries, 4)`` ``uint8``.
    - Sample formats: ``uint8`` (``<= 8``-bit), ``uint16`` (``9..=16``-bit,
      values in low bits), or ``float32`` (``32``-bit).
    """

    def __buffer__(self, flags: int, /) -> memoryview:
        """Export a read-only buffer view.

        Parameters
        ----------
        flags: int
            Buffer protocol request flags.

        Returns
        -------
        :class:`memoryview`
            Read-only view over the plane's pixel or palette samples.

        Raises
        ------
        BufferError
            Writable access was requested or the buffer view pointer is null.
        """

@final
class Image(Buffer):
    """An immutable opened image, animation frame, or in-memory image.

    Notes
    -----
    File-backed images read only headers on :func:`open` and decode pixels
    lazily on first access. Supports the read-only buffer protocol (``(H, W)``
    for 1-channel or ``(H, W, C)`` for multi-channel) **except**
    ``"YUV"``/``"YUVA"`` images, which are planar (use :attr:`planes` or
    :meth:`convert`).
    """

    @property
    def width(self) -> int:
        """Width in pixels, after EXIF orientation if ``apply_orientation=True``.

        Returns
        -------
        :class:`int`
            Image width in pixels.
        """

    @property
    def height(self) -> int:
        """Height in pixels, after EXIF orientation if ``apply_orientation=True``.

        Returns
        -------
        :class:`int`
            Image height in pixels.
        """

    @property
    def size(self) -> tuple[int, int]:
        """Image dimensions ``(width, height)`` in pixels.

        Returns
        -------
        Tuple[int, int]
            ``(width, height)`` after EXIF orientation if applied.
        """

    @property
    def mode(
        self,
    ) -> Literal[
        "L",
        "I;16",
        "I;16S",
        "I;32",
        "I;32S",
        "F",
        "LA",
        "RGB",
        "RGBA",
        "P",
        "CMYK",
        "CMYKA",
        "YUV",
        "YUVA",
        "LAB",
        "LABA",
        "XYZ",
        "XYZA",
    ]:
        """Pixel mode string.

        Returns
        -------
        :class:`str`
            One of ``"L"``, ``"I;16"``, ``"I;16S"``, ``"I;32"``, ``"I;32S"``,
            ``"F"``, ``"LA"``, ``"RGB"``, ``"RGBA"``, ``"P"``, ``"CMYK"``,
            ``"CMYKA"``, ``"YUV"``, ``"YUVA"``, ``"LAB"``, ``"LABA"``,
            ``"XYZ"``, ``"XYZA"``.

        Notes
        -----
        - ``"L"`` is 8-bit unsigned grayscale; ``"I;16"``, ``"I;16S"``,
          ``"I;32"`` and ``"I;32S"`` are the 16 and 32-bit signed and unsigned
          integer gray modes. ``bit_depth`` reports the width either way.
        - ``"F"`` is 32-bit float grayscale; float RGB/RGBA/CMYK keep ``"RGB"``,
          ``"RGBA"``, ``"CMYK"``, ``"CMYKA"`` with ``bit_depth == 32`` and
          ``is_float == True``. Unsigned 32-bit RGB/RGBA keep the same mode with
          ``is_float == False``.
        - ``"P"`` holds 8-bit palette indices with colours in :attr:`palette`.
        - ``"LAB*"`` and ``"XYZ*"`` come from :meth:`icc_transform`, :func:`new`,
          or :func:`from_array`.
        """

    @property
    def channels(self) -> int:
        """Number of channels in the pixel data (``1`` for ``"P"``, ``3``/``4`` for ``"YUV"``/``"YUVA"``).

        Returns
        -------
        :class:`int`
            Channel count.
        """

    @property
    def subsampling(self) -> Literal["4:2:0", "4:2:2", "4:4:0", "4:4:4"] | None:
        """Chroma subsampling for ``"YUV"``/``"YUVA"``, else ``None``.

        Returns
        -------
        :class:`str` | :class:`None`
            ``"4:2:0"``, ``"4:2:2"``, ``"4:4:0"``, ``"4:4:4"``, or ``None``.

        Notes
        -----
        Odd-dimensioned files are upsampled to ``"4:4:4"`` on decode.
        """

    @property
    def chroma_site(self) -> tuple[float, float] | None:
        """``(across, down)`` position of chroma sample 0 on the luma grid.

        Returns
        -------
        :class:`tuple[float, float]` | `None`
            Each is ``0.0`` on the first luma sample, ``0.5`` between the first
            two and ``1.0`` on the second. ``None`` unless chroma is subsampled.

        Notes
        -----
        A file that states no position is read as ``(0.0, 0.5)`` for 4:2:0.
        """

    @property
    def cicp(self) -> tuple[int, int, int, bool] | None:
        """``(primaries, transfer, matrix, full_range)`` H.273 codes, if stated.

        Returns
        -------
        :class:`tuple[int, int, int, bool]` | `None`
            CICP tuple, or ``None``.

        Raises
        ------
        DecodeError
            Bitstream decode failed when probing CICP from an un-decoded YUV file.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Some HEIC files carry CICP only in the coded bitstream, so reading
        ``.cicp`` on an un-decoded YUV file may trigger decoding.
        """

    @property
    def bit_depth(self) -> int:
        """Bits per sample: ``8``, ``10``, ``12``, ``16``, or ``32`` (``float32``).

        Returns
        -------
        :class:`int`
            Sample bit depth.

        Notes
        -----
        9..=16-bit integer samples are stored in ``uint16`` with values in the
        low bits (e.g. 10-bit white is ``1023``, not ``65535``).
        """

    @property
    def is_float(self) -> bool:
        """Whether samples are 32-bit floats (``bit_depth == 32``).

        Returns
        -------
        :class:`bool`
            ``True`` for 32-bit float samples.
        """

    @property
    def icc_profile(self) -> bytes | None:
        """Raw ICC profile bytes attached to this image, if any.

        Returns
        -------
        Optional[bytes]
            Embedded or assigned ICC bytes, or ``None``.
        """

    @property
    def profile(self) -> Profile | None:
        """Parsed :attr:`icc_profile`, or ``None``.

        Returns
        -------
        :class:`Profile` | `None`
            Parsed ICC profile, or ``None``.

        Raises
        ------
        ValueError
            Embedded :attr:`icc_profile` bytes cannot be parsed as a valid ICC profile.
        """

    def with_profile(self, profile: ProfileName | Buffer | Profile | None) -> Image:
        """Return an image sharing these pixels, tagged with ``profile`` (or ``None``).

        Does not convert pixel values (use :meth:`icc_transform` for that).

        Parameters
        ----------
        profile: Optional[Union[ProfileName, Buffer, Profile]]
            New ICC profile to attach, or ``None`` to strip it.

        Returns
        -------
        :class:`Image`
            Image sharing pixel buffers with the updated profile tag.

        Raises
        ------
        ValueError
            Invalid profile, or ``profile``'s colour family does not match this
            image's mode.
        TypeError
            ``profile`` is not a :class:`Profile`, :class:`str`, :class:`Buffer`,
            or ``None``.
        """

    def with_planes(self, planes: Sequence[Buffer]) -> Image:
        """Return a copy of this image holding other samples.

        Mode, bit depth, size, subsampling, CICP, ICC profile, palette, EXIF and
        DPI are kept.

        Parameters
        ----------
        planes: Sequence[Buffer]
            One array for each of :attr:`planes`, with the same shape and type.
            The samples are copied.

        Returns
        -------
        :class:`Image`
            New image with those samples.

        Raises
        ------
        ValueError
            Wrong number of planes or shape, a sample too large for the bit
            depth, or an index past the end of the palette.
        TypeError
            An array whose type does not fit the bit depth.
        DecodeError
            Decoding this image failed.

        Notes
        -----
        Only the type and range of the samples are checked. For limited range
        YUV, keeping them in range is the caller's job.
        """

    def with_palette(self, palette: Buffer) -> Image:
        """Return a copy of this ``"P"`` image with other colours.

        The indices, mode, size, ICC profile, EXIF and DPI are kept.

        Parameters
        ----------
        palette: Buffer
            ``uint8`` array with the shape of :attr:`palette`. The colours are
            copied.

        Returns
        -------
        :class:`Image`
            New image with that colour table.

        Raises
        ------
        ValueError
            Not a palette image, or a different shape.
        TypeError
            An array that is not ``uint8``.
        DecodeError
            Decoding this image failed.
        """

    @property
    def exif(self) -> bytes | None:
        """Raw EXIF bytes from the source file, if any (``None`` for :func:`new`/:func:`from_array`).

        Returns
        -------
        Optional[bytes]
            EXIF payload bytes, or ``None``.

        Notes
        -----
        When ``apply_orientation=True`` (or after :meth:`rot`/:meth:`flip`), the
        EXIF orientation tag is reset to ``1`` (upright) so encoders do not
        rotate twice.
        """

    @property
    def dpi(self) -> tuple[float, float] | None:
        """``(x_dpi, y_dpi)`` from the file header, if stated.

        Returns
        -------
        Optional[Tuple[float, float]]
            Horizontal and vertical resolution in DPI, or ``None``.
        """

    @property
    def orientation(self) -> int:
        """EXIF orientation code (``1``..``8``, ``1`` is upright) stated in the file header.

        Returns
        -------
        :class:`int`
            Original header orientation code (``1`` for in-memory images).

        Notes
        -----
        Still reports the file's original header code even when
        ``apply_orientation=True`` already rotated the decoded pixels.
        """

    @property
    def n_frames(self) -> int:
        """Frame count for animations or page count for multi-page TIFFs.

        Returns
        -------
        :class:`int`
            Number of frames/pages (``1`` for still images and any
            derived/converted image).
        """

    @property
    def is_animated(self) -> bool:
        """Whether this image is an animated sequence (APNG, GIF, WebP, JXL, AVIF, HEIC).

        Returns
        -------
        :class:`bool`
            ``True`` for animated sequences.

        Notes
        -----
        ``False`` for multi-page TIFFs (check :attr:`n_frames`) and ``False`` on
        derived/converted images.
        """

    @property
    def loop_count(self) -> int | None:
        """Animation repeat count (``0`` means loop forever), if stated.

        Returns
        -------
        Optional[int]
            Loop count, or ``None``.
        """

    @property
    def duration(self) -> float | None:
        """Display duration of this frame in seconds, or ``None`` for still images / TIFF pages.

        Returns
        -------
        Optional[float]
            Frame duration in seconds, or ``None``.
        """

    @property
    def planes(self) -> tuple[Plane, ...]:
        """Decoded pixel planes (triggers decode on first access).

        Returns
        -------
        Tuple[Plane, ...]
            One plane for interleaved or ``"P"`` images; ``(Y, U, V)`` or
            ``(Y, U, V, A)`` for ``"YUV"``/``"YUVA"``.

        Raises
        ------
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.
        """

    @property
    def palette(self) -> Plane | None:
        """``(entries, 3)`` or ``(entries, 4)`` ``uint8`` colour table for ``"P"`` images.

        Triggers decode on first access.

        Returns
        -------
        Optional[Plane]
            Palette table, or ``None`` for non-palette images.

        Raises
        ------
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.
        """

    def frame(self, index: int) -> Image:
        """Return frame or TIFF page ``index`` as its own :class:`Image`.

        Parameters
        ----------
        index: int
            Zero-based frame or page index.

        Returns
        -------
        :class:`Image`
            Standalone image for the requested frame or page.

        Raises
        ------
        IndexError
            ``index`` is out of range (``>= n_frames``).
        DecodeError
            Reading a TIFF page failed or the page exceeds ``max_pixels``.
        OSError
            File read failed.

        Notes
        -----
        On derived/converted images (``n_frames == 1``), ``frame(0)`` returns
        ``self``.
        """

    def resize(
        self,
        size: tuple[int, int] | None = None,
        kernel: Kernel = "lanczos3",
        *,
        scale: float | tuple[float, float] | None = None,
        linear: bool = False,
    ) -> Image:
        """Return a resized copy of ``size`` ``(width, height)`` or scaled by ``scale``.

        Parameters
        ----------
        size: Optional[Tuple[int, int]]
            Target ``(width, height)`` in pixels (each ``1..=65536``). Mutually
            exclusive with ``scale``.
        kernel: Kernel
            Resampling filter kernel. Defaults to ``"lanczos3"``.
        scale: Optional[Union[float, Tuple[float, float]]]
            Positive scale factor or ``(scale_x, scale_y)``. Mutually exclusive
            with ``size``.
        linear: bool
            Filter in linear light instead of encoded values.

        Returns
        -------
        :class:`Image`
            Resized image.

        Raises
        ------
        ValueError
            Neither or both of ``size`` and ``scale`` given, ``scale <= 0``,
            target side outside ``1..=65536``, or unknown ``kernel``.
        DecodeError
            Pixel decoding, resampling, or memory allocation failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - Preserves mode and layout, except ``"P"`` is expanded to RGB(A) first.
          ``"YUV"`` stays ``"YUV"``, though odd target dimensions fall back to
          ``"4:4:4"``.
        - ``"area"`` is our exact premultiplied area average; ``"box"`` is
          pic-scale's box filter (spans 2x scale, blurrier than Pillow's ``BOX``).
        - Alpha is premultiplied during resampling except in ``"YUV"`` planes and
          5-channel ``"CMYKA"``.
        - ``linear=True`` linearizes using the file's sRGB/PQ/HLG curve (or
          assumes float files are already linear); for ``"YUV"``, routes through
          RGB and back; has no effect on CMYK/Lab/XYZ.
        """

    def thumbnail(
        self,
        size: tuple[int, int],
        *,
        kernel: Kernel = "lanczos3",
        crop: bool = False,
        linear: bool = False,
    ) -> Image:
        """Return a downscaled copy fitting within ``size`` ``(width, height)``, never enlarging.

        Parameters
        ----------
        size: Tuple[int, int]
            Target bounding box ``(width, height)`` (each ``1..=65536``).
        kernel: Kernel
            Resampling filter kernel. Defaults to ``"lanczos3"``.
        crop: bool
            If ``True``, fill ``size`` and centre-crop the overflow instead of
            fitting inside.
        linear: bool
            Filter in linear light instead of encoded values.

        Returns
        -------
        :class:`Image`
            Downscaled image in ``"L"``, ``"LA"``, ``"RGB"``, or ``"RGBA"``.

        Raises
        ------
        ValueError
            Target side outside ``1..=65536`` or unknown ``kernel``.
        DecodeError
            Decoding or resizing failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - Always outputs ``"L"``, ``"LA"``, ``"RGB"``, or ``"RGBA"`` (non-sRGB
          profiles, CMYK, YUV, Lab, and XYZ are converted to sRGB or gray).
        - Uses reduced-size decoding (JPEG, WebP, JPEG 2000) when available,
          unless ``linear=True`` or pixels are already decoded.
        - Broken or mismatched embedded ICC profiles are silently ignored.
        """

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
    ) -> Image:
        """Convert pixels into ``profile``.

        Reads pixels as ``input_profile``, else embedded :attr:`icc_profile`,
        else :attr:`cicp`, else sRGB (linear sRGB for float files).

        Parameters
        ----------
        profile: Union[ProfileName, Buffer, Profile]
            Target ICC profile.
        intent: Intent
            Rendering intent. Defaults to ``"relative"``.
        input_profile: Optional[Union[ProfileName, Buffer, Profile]]
            Override source profile instead of using embedded ICC / CICP / default.
        black_point_compensation: bool
            Scale linear light so source black maps to destination black.
        interpolation: Interpolation
            LUT interpolation method for table profiles. Defaults to ``"tetrahedral"``.
        high_precision: bool
            Use higher-precision barycentric LUT weights.
        fixed_point: bool
            Prefer faster fixed-point math where supported.
        use_cicp: bool
            Let a profile's embedded CICP transfer override its TRC tag.
        extended_range: bool
            Preserve out-of-``[0, 1]`` float values between matrix profiles.

        Returns
        -------
        :class:`Image`
            New image in ``profile``'s colour space with :attr:`icc_profile` updated.

        Raises
        ------
        ValueError
            Unknown ``intent``/``interpolation`` or invalid ``profile``/``input_profile``.
        TypeError
            Invalid ``profile`` or ``input_profile`` type.
        DecodeError
            Missing ``input_profile`` for CMYK/LAB/XYZ without an embedded
            profile, source profile space mismatches the image, profile pair
            cannot be joined, or pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - Output mode follows ``profile`` (``"LAB*"``, ``"XYZ*"``, ``"CMYK*"``,
          ``"RGB*"``, ``"L*"``); bit depth and alpha are preserved.
        - XYZ is linear, so 8-bit XYZ crushes shadows (prefer 16-bit or float).
        - For transforming many images with the same pair, :class:`Transform` is faster.
        """

    def hasalpha(self) -> bool:
        """Return whether the image has an alpha channel.

        Returns
        -------
        :class:`bool`
            ``True`` if the image includes alpha.
        """

    def crop(self, box: tuple[int, int, int, int]) -> Image:
        """Return pixels inside ``box`` ``(left, top, right, bottom)``.

        Parameters
        ----------
        box: Tuple[int, int, int, int]
            Crop rectangle ``(left, top, right, bottom)`` within ``(0, 0, width, height)``.

        Returns
        -------
        :class:`Image`
            Cropped image.

        Raises
        ------
        ValueError
            ``box`` is empty or extends outside the image bounds.
        DecodeError
            Pixel decoding or upsampling failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Keeps ``"P"`` and ``"YUV"`` layouts, except cropping ``"YUV"`` on
        coordinates or sizes not aligned to chroma subsampling upsamples
        chroma to ``"4:4:4"``.
        """

    def rot(self, angle: int) -> Image:
        """Return a copy rotated clockwise by ``angle``.

        Parameters
        ----------
        angle: int
            Clockwise angle in degrees; must be a multiple of ``90``.

        Returns
        -------
        :class:`Image`
            Rotated image with EXIF orientation reset to upright.

        Raises
        ------
        ValueError
            ``angle`` is not a multiple of ``90``.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Preserves ``"P"`` and ``"YUV"`` layouts.
        """

    def flip(self, direction: Literal["horizontal", "vertical"]) -> Image:
        """Return a horizontally or vertically mirrored copy.

        Parameters
        ----------
        direction: str
            ``"horizontal"`` (left-to-right) or ``"vertical"`` (top-to-bottom).

        Returns
        -------
        :class:`Image`
            Mirrored image with EXIF orientation reset to upright.

        Raises
        ------
        ValueError
            ``direction`` is not ``"horizontal"`` or ``"vertical"``.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Preserves ``"P"`` and ``"YUV"`` layouts.
        """

    def lut(self, table: Buffer | Sequence[float]) -> Image:
        """Map integer samples through a 1D lookup table of ``2 ** bit_depth`` entries.

        Parameters
        ----------
        table: Union[Buffer, Sequence[float]]
            A 1D ``(entries,)`` buffer or list for all colour channels, a 2D
            ``(entries, channels)`` buffer, or a flat list/tuple of channel
            tables concatenated.

        Returns
        -------
        :class:`Image`
            Image with remapped sample values.

        Raises
        ------
        ValueError
            Image is 32-bit float, table length is not ``1 << bit_depth``, or
            channel table count does not match ``1``, colour channels, or all channels.
        TypeError
            Buffer ``table`` dtype is not ``uint8``, ``uint16``, or ``float32``.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - Expands ``"YUV"`` and ``"P"`` to RGB first.
        - A single table maps colour channels and leaves alpha unchanged (scaled
          if output depth changes).
        - Passing a :class:`Buffer` sets output ``bit_depth`` from its dtype
          (``uint8`` -> 8, ``uint16`` -> 16 or kept 10/12 if values fit,
          ``float32`` -> 32); passing a Python list/tuple keeps the current ``bit_depth``.
        """

    def histogram(self) -> list[int]:
        """Return concatenated per-channel sample counts.

        Returns
        -------
        List[int]
            Counts of length ``channels * (1 << bit_depth)``, channel by channel.

        Raises
        ------
        DecodeError
            Image is 32-bit float, or pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Counts indices on ``"P"`` images and raw stored planes on ``"YUV"`` images.
        """

    def extrema(
        self,
    ) -> tuple[int, int] | tuple[float, float] | tuple[tuple[int, int], ...] | tuple[tuple[float, float], ...]:
        """Return ``(min, max)`` for 1-channel images, or one ``(min, max)`` pair per channel/plane.

        Returns
        -------
        Union[Tuple[int, int], Tuple[float, float], tuple]
            ``(min, max)`` pair for 1-channel images, or a tuple of ``(min, max)``
            pairs for multi-channel/plane images.

        Raises
        ------
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        ``NaN`` values in float images are ignored; ``"P"`` reports index
        extrema; ``"YUV"`` reports per-plane extrema.
        """

    def channel(self, channel: int | str) -> Image:
        """Extract one channel as a single-channel grayscale (``"L"`` or ``"F"``) image.

        Parameters
        ----------
        channel: Union[int, str]
            Channel index (negative allowed), ``"A"`` for alpha, or a mode
            letter (``"L"``, ``"R"``, ``"G"``, ``"B"``, ``"C"``, ``"M"``,
            ``"Y"``, ``"K"``, ``"U"``, ``"V"``).

        Returns
        -------
        :class:`Image`
            Single-channel ``"L"`` (or ``"F"`` for float) image.

        Raises
        ------
        IndexError
            Channel index is out of range or letter is not valid for this mode.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - ``"LAB*"`` and ``"XYZ*"`` have no letter mapping—use integer indices
          (or ``"A"``).
        - Expands ``"P"`` to RGB(A) first. On ``"YUV"``, extracts the stored
          plane directly (so ``"U"`` and ``"V"`` keep their subsampled dimensions).
        - Only extracting channel ``0`` of ``"L"``/``"LA"``/``"F"`` preserves
          ``icc_profile``.
        """

    def filter(
        self,
        kernel: Sequence[Sequence[float]],
        scale: float | None = None,
        offset: float = 0.0,
        edge: Edge = "clamp",
    ) -> Image:
        """Convolve every channel with ``kernel``, alpha included, as ``ImageFilter.Kernel`` does.

        Row ``0`` of the kernel lies over the pixels above, as in NumPy and
        OpenCV. Pillow reads the rows bottom to top, so a kernel written for it
        needs its rows reversed.

        Parameters
        ----------
        kernel: Sequence[Sequence[float]]
            Rows of weights, an odd number of rows of the same odd length.
        scale: float | None
            The sum is divided by this. Defaults to the sum of the kernel, or
            ``1`` when that is zero.
        offset: float
            Added to every sample after the division, in the image's own units
            (``255`` is white at 8 bits, ``1.0`` in float images).
        edge: str
            What lies past the edge: the nearest pixel (``"clamp"``), the image
            repeated (``"wrap"``), mirrored with the edge pixel doubled
            (``"reflect"``) or not (``"reflect101"``), or zeros (``"constant"``).

        Returns
        -------
        :class:`Image`
            Filtered image, in the same mode and depth.

        Raises
        ------
        ValueError
            ``kernel`` is empty, uneven, or has an even side, ``scale`` is zero,
            or a value is not finite or ``edge`` is unknown.
        """

    def blur(self, radius: float, method: BlurMethod = "gaussian") -> Image:
        """Blur the image, repeating edge pixels. Colour is weighed by alpha, so clear pixels do not bleed in.

        Parameters
        ----------
        radius: float
            For ``"gaussian"``, the standard deviation in pixels (Pillow's
            ``GaussianBlur`` radius); for ``"box"`` and ``"stack"``, the
            half-width of the window, rounded to whole pixels. ``0`` returns the
            image as it is. At most ``1000``.
        method: str
            ``"gaussian"`` is exact, and its cost grows with ``radius``. ``"box"``
            is the mean of a ``2 * radius + 1`` square, and runs on one thread.
            ``"stack"`` weighs the window with a triangle, close to a Gaussian
            of about half the radius, at a cost that does not depend on it.

        Returns
        -------
        :class:`Image`
            Blurred image, in the same mode and depth.

        Raises
        ------
        ValueError
            ``radius`` is negative, not finite or too large, or ``method`` is unknown.
        """

    def min_filter(self, size: int = 3) -> Image:
        """Take the smallest value of every ``size x size`` neighbourhood, channel by channel (alpha too).

        Dark areas grow, as with ``ImageFilter.MinFilter`` (erosion); edge pixels are repeated outwards.

        Parameters
        ----------
        size: int
            Odd window width/height up to ``255``. Defaults to ``3``. The cost
            grows with ``size``.

        Returns
        -------
        :class:`Image`
            Filtered image, in the same mode and depth.

        Raises
        ------
        ValueError
            ``size`` is even or greater than ``255``.
        """

    def max_filter(self, size: int = 3) -> Image:
        """Take the largest value of every ``size x size`` neighbourhood, channel by channel (alpha too).

        Light areas grow, as with ``ImageFilter.MaxFilter`` (dilation); edge pixels are repeated outwards.

        Parameters
        ----------
        size: int
            Odd window width/height up to ``255``. Defaults to ``3``. The cost
            grows with ``size``.

        Returns
        -------
        :class:`Image`
            Filtered image, in the same mode and depth.

        Raises
        ------
        ValueError
            ``size`` is even or greater than ``255``.
        """

    def median(self, size: int = 3) -> Image:
        """Apply a ``size x size`` per-channel median filter, repeating edge pixels.

        Parameters
        ----------
        size: int
            Odd kernel width/height up to ``31``. Defaults to ``3``.

        Returns
        -------
        :class:`Image`
            Filtered image.

        Raises
        ------
        ValueError
            ``size`` is even or greater than ``31``.
        DecodeError
            Pixel decoding or memory allocation failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Expands ``"YUV"`` and ``"P"`` to RGB first.
        """

    def tonemap(
        self,
        profile: ProfileName | Buffer | Profile | None = None,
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
        input_profile: ProfileName | Buffer | Profile | None = None,
    ) -> Image:
        """Tone-map HDR (PQ, HLG, or linear ``float32``) pixels into an SDR RGB ``profile``.

        Parameters
        ----------
        profile: Optional[Union[ProfileName, Buffer, Profile]]
            Target SDR RGB profile. Defaults to ``"srgb"``.
        method: str
            Tone-mapping curve. Defaults to ``"bt2408"``.
        content_peak: Optional[float]
            HDR content peak luminance in cd/m². Defaults to :attr:`content_peak`,
            else ``1000.0``.
        display_peak: float
            Target display peak luminance in cd/m². Defaults to ``203.0``.
        space: str
            Working space for the curve: ``"rgb"`` (per channel), ``"yrg"``
            (luminance only), or ``"jzazbz"`` (perceived lightness).
        exposure: float
            Linear exposure multiplier applied before tone mapping.
        look: Optional[Dict[str, Union[float, Tuple[float, float, float]]]]
            Custom parameters for ``method="agx-custom"`` with keys ``"slope"``,
            ``"power"``, ``"saturation"``, and ``"offset"``.
        input_profile: Optional[Union[ProfileName, Buffer, Profile]]
            Override source HDR profile instead of file CICP / embedded profile.

        Returns
        -------
        :class:`Image`
            Tone-mapped SDR RGB(A) image tagged with ``profile``.

        Raises
        ------
        ValueError
            Target ``profile`` is not RGB, ``content_peak``/``display_peak``/``exposure``
            is not positive finite, unknown ``space``, ``look`` passed without
            ``method="agx-custom"``, unknown ``look`` key, or invalid profile.
        DecodeError
            Source is neither ``float32`` nor PQ/HLG, unknown ``method``,
            or decoding/mapping failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - When ``input_profile`` is ``None``, CICP PQ/HLG codes take precedence
          over an embedded fallback ICC profile.
        - ``float32`` inputs are treated as linear light with ``1.0 == 203 cd/m²``
          and output at ``16``-bit integer; integer PQ/HLG inputs keep their bit depth.
        - Non-RGB inputs (e.g. YUV) convert to RGB before tone mapping.
        """

    @property
    def content_peak(self) -> float | None:
        """HDR content peak luminance in cd/m² stated in the file, if any.

        Returns
        -------
        Optional[float]
            Peak luminance in cd/m², or ``None``.
        """

    @property
    def gain_map(self) -> GainMap | None:
        """Embedded ISO 21496-1 or Ultra HDR XMP gain map, if present.

        Returns
        -------
        Optional[GainMap]
            The gain map and its metadata, or ``None``.

        Raises
        ------
        DecodeError
            Embedded gain map image failed to decode.
        OSError
            Reading the source file failed.

        Notes
        -----
        Apple's legacy HEIC gain map format is not supported. Accessing this
        property reads the source file and decodes the map image.
        """

    def apply_gain_map(self, headroom: float | None = None) -> Image:
        """Apply the embedded gain map, returning linear ``float32`` RGB(A) (``1.0`` = SDR white).

        Parameters
        ----------
        headroom: Optional[float]
            Display-to-SDR peak brightness ratio (``>= 1.0``). ``None`` applies
            the full gain map.

        Returns
        -------
        :class:`Image`
            Linear ``float32`` ``"RGB"`` or ``"RGBA"`` image ready for
            :meth:`tonemap` or :meth:`icc_transform`.

        Raises
        ------
        ValueError
            Image has no gain map, or ``headroom < 1.0`` (or non-finite).
        DecodeError
            Base image is not RGB, or decoding/colour transform failed.
        OSError
            Reading the source file failed.
        """

    def quantize(
        self,
        palette: Image | Buffer | Sequence[int] | Sequence[Sequence[int]] | None = None,
        *,
        colors: int | None = None,
        dither: Literal["floyd-steinberg"] | None = "floyd-steinberg",
    ) -> Image:
        """Convert an 8-bit gray or RGB(A) image to 8-bit palette mode (``"P"``).

        Without ``palette``, selects up to ``colors`` by median cut.

        Parameters
        ----------
        palette: Optional[Union[Image, Buffer, Sequence[Union[int, Sequence[int]]]]]
            Explicit palette: a ``"P"`` image, ``(entries, 3 or 4)`` ``uint8``
            buffer, sequence of gray levels, or sequence of RGB/RGBA entries.
        colors: Optional[int]
            Maximum palette size (``1..=256``, defaults to ``256``) when
            ``palette`` is omitted.
        dither: Optional[str]
            ``"floyd-steinberg"`` or ``None``.

        Returns
        -------
        :class:`Image`
            8-bit ``"P"`` image with :attr:`palette`.

        Raises
        ------
        ValueError
            Image is not 8-bit gray or RGB(A), both ``palette`` and ``colors``
            were given, ``colors`` outside ``1..=256``, unknown ``dither``,
            invalid ``palette``, or a 3-channel RGB palette was given for an
            image with alpha.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - Supplied non-alpha palettes are matched on colours quantized to top 6
          bits (matching Pillow).
        - Drops ``icc_profile`` if the source image was grayscale.
        """

    @property
    def palette_bit_depth(self) -> int | None:
        """Bits per index stored in a palette file (``1``, ``2``, ``4``, or ``8``).

        Returns
        -------
        Optional[int]
            Stored index bit depth, or ``None`` for non-palette images.
        """

    def flatten(self, background: Color | None = None) -> Image:
        """Composite alpha over ``background`` and drop the alpha channel.

        Parameters
        ----------
        background: Optional[Color]
            Background colour in sample units. Defaults to white (or all-zero
            ink for CMYK).

        Returns
        -------
        :class:`Image`
            Opaque image without an alpha channel.

        Raises
        ------
        ValueError
            Invalid ``background``, or ``background`` omitted for ``"LABA"`` or
            ``"XYZA"``.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Expands ``"YUV"`` and ``"P"`` to RGB first.
        """

    def drop_alpha(self) -> Image:
        """Return a copy without an alpha channel, keeping mode and depth.

        The colour channels keep their values: nothing is composited over a
        background, unlike :meth:`flatten`. A ``"P"`` image keeps its indices
        and its palette loses its alpha column. Float ``"LA"`` becomes ``"F"``.

        Returns
        -------
        :class:`Image`
            The same pixels without alpha, or a copy when there was none.

        Raises
        ------
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.
        """

    def paste(self, other: Image, position: tuple[int, int] = (0, 0), *, mask: Image | None = None) -> Image:
        """Return a copy with ``other`` pasted at ``position`` ``(x, y)``, clipping outside bounds.

        Parameters
        ----------
        other: Image
            Image to paste, converted to this image's mode and bit depth.
        position: Tuple[int, int]
            Top-left ``(x, y)`` destination coordinate. Defaults to ``(0, 0)``.
        mask: Optional[Image]
            Optional blend mask matching ``other``'s size; must be grayscale or
            have an alpha channel (whose alpha is used).

        Returns
        -------
        :class:`Image`
            New image with ``other`` composited onto it.

        Raises
        ------
        ValueError
            ``mask`` is neither grayscale nor has alpha, or ``mask.size != other.size``.
        DecodeError
            Pixel decoding or mode conversion failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        Expands ``"YUV"`` and ``"P"`` on ``self`` to RGB first.
        """

    def embed(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        *,
        extend: Literal["black", "white", "background", "copy", "repeat", "mirror"] | None = None,
        background: Color | None = None,
    ) -> Image:
        """Place this image at ``(x, y)`` on a ``width x height`` canvas.

        Parameters
        ----------
        x: int
            Horizontal offset of this image on the new canvas.
        y: int
            Vertical offset of this image on the new canvas.
        width: int
            Output canvas width (``1..=65536``).
        height: int
            Output canvas height (``1..=65536``).
        extend: Optional[str]
            How uncovered canvas pixels are filled: ``"black"``, ``"white"``,
            ``"background"``, ``"copy"``, ``"repeat"``, or ``"mirror"``.
        background: Optional[Color]
            Fill colour when ``extend="background"`` (or ``extend=None``).

        Returns
        -------
        :class:`Image`
            New ``width x height`` image.

        Raises
        ------
        ValueError
            ``width``/``height`` outside ``1..=65536``, unknown ``extend``,
            ``background`` given without ``extend="background"`` (or missing
            with ``extend="background"``), or invalid ``background``.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - ``extend`` defaults to ``"background"`` if ``background`` is given,
          else ``"black"``.
        - Expands ``"YUV"`` and ``"P"`` to RGB first.
        """

    def convert(
        self,
        mode: Literal[
            "L",
            "I;16",
            "I;16S",
            "I;32",
            "I;32S",
            "F",
            "LA",
            "RGB",
            "RGBA",
            "CMYK",
            "CMYKA",
            "LAB",
            "LABA",
            "XYZ",
            "XYZA",
            "YUV",
            "YUVA",
        ]
        | None = None,
        *,
        bit_depth: Literal[8, 10, 12, 16, 32] | None = None,
        subsampling: Literal["4:2:0", "4:2:2", "4:4:4"] | None = None,
        matrix: Literal["bt601", "bt709", "bt2020"] | None = None,
        full_range: bool | None = None,
        weights: tuple[float, float, float] | None = None,
    ) -> Image:
        """Convert pixel mode, bit depth, and/or YUV layout.

        With ``mode=None``, keeps gray as gray (``"L"``/``"I;16"``/
        ``"I;16S"``/``"I;32"``/``"I;32S"``/``"LA"``/``"F"``) and converts
        anything else to ``"RGB"``/``"RGBA"``. Unspecified options are inherited
        from the source image.

        Parameters
        ----------
        mode: Optional[str]
            Target mode: ``"L"``, ``"I;16"``, ``"I;16S"``, ``"I;32"``,
            ``"I;32S"``, ``"F"``, ``"LA"``, ``"RGB"``, ``"RGBA"``, ``"CMYK"``,
            ``"CMYKA"``, ``"YUV"``, or ``"YUVA"``. ``"LAB(A)"`` and
            ``"XYZ(A)"`` only change the depth or alpha of an image already in
            that space.
        bit_depth: Optional[Literal[8, 10, 12, 16, 32]]
            Target bits per sample (``32`` is float).
        subsampling: Optional[str]
            Chroma subsampling for ``"YUV"``/``"YUVA"``: ``"4:2:0"``,
            ``"4:2:2"``, or ``"4:4:4"``.
        matrix: Optional[Literal["bt601", "bt709", "bt2020"]]
            YCbCr matrix equations for ``"YUV"``/``"YUVA"``.
        full_range: Optional[bool]
            Whether ``"YUV"``/``"YUVA"`` uses full range (``0..255``) rather
            than studio/limited range.
        weights: Optional[Tuple[float, float, float]]
            RGB-to-gray ``(red, green, blue)`` luma weights for ``"L"``,
            ``"LA"``, or ``"F"``. Defaults to BT.709 ``(0.2126, 0.7152, 0.0722)``, the weights of
            sRGB's primaries; Pillow uses BT.601 ``(0.299, 0.587, 0.114)``.

        Returns
        -------
        :class:`Image`
            Converted image.

        Raises
        ------
        ValueError
            Unknown ``mode``/``subsampling``/``matrix``, ``mode="P"``, invalid
            ``bit_depth`` (e.g. non-32 for ``"F"``, or ``>12`` for ``"YUV"``),
            YUV-only arguments passed for non-YUV, or ``weights`` passed for
            non-gray mode.
        DecodeError
            Pixel decoding or conversion failed (e.g. converting from ``"LAB"``
            or ``"XYZ"``, which requires :meth:`icc_transform`).
        OSError
            File read failed during lazy decode.

        Notes
        -----
        - Cannot convert to ``"P"`` (use :meth:`quantize`) or ``"LAB"``/``"XYZ"``
          (use :meth:`icc_transform`).
        - ``"F"`` is always 32-bit float; converting ``"F"`` to ``"L"`` without
          ``bit_depth`` defaults to ``8``-bit.
        - ``"YUV"``/``"YUVA"`` supports ``bit_depth`` ``8``, ``10``, or ``12``
          only (defaults to ``min(depth, 12)``). Odd dimensions cannot be
          subsampled and stay ``"4:4:4"``.
        - YUV-to-YUV with matching matrix equations requantizes/resamples chroma
          directly without going through RGB (assuming full-range BT.601 if
          unspecified).
        - CMYK converts via an algebraic formula without an ICC profile (use
          :meth:`icc_transform` for colour-managed CMYK). Changing colour family
          drops ``icc_profile``.
        """

    def load(self) -> Image:
        """Decode pixels immediately instead of lazily on first access.

        Returns
        -------
        :class:`Image`
            ``self``, with decoded planes cached.

        Raises
        ------
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed.
        """

    def tobytes(self) -> bytes:
        """Return concatenated raw bytes of all decoded planes.

        Returns
        -------
        :class:`bytes`
            Raw sample bytes (``Y + U + V [+ A]`` for ``"YUV"``/``"YUVA"``).

        Raises
        ------
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.
        """

    def __buffer__(self, flags: int, /) -> memoryview:
        """Export a read-only zero-copy buffer view.

        Parameters
        ----------
        flags: int
            Buffer protocol request flags.

        Returns
        -------
        :class:`memoryview`
            Read-only view of shape ``(H, W)`` (1-channel) or ``(H, W, C)``.

        Raises
        ------
        BufferError
            Image is planar (``"YUV"``/``"YUVA"``), view is null, or writable
            access was requested.
        DecodeError
            Pixel decoding failed.
        OSError
            File read failed during lazy decode.
        """

@final
class GainMap:
    """ISO 21496-1 or Ultra HDR XMP gain map and its decoding parameters."""

    @property
    def image(self) -> Image:
        """Decoded gain map :class:`Image` (oriented to match the base image).

        Returns
        -------
        :class:`Image`
            The gain map image.
        """

    @property
    def min(self) -> tuple[float, float, float]:
        """Per-channel ``(R, G, B)`` minimum gain in log2 stops.

        Returns
        -------
        Tuple[float, float, float]
            Minimum gain per channel.
        """

    @property
    def max(self) -> tuple[float, float, float]:
        """Per-channel ``(R, G, B)`` maximum gain in log2 stops.

        Returns
        -------
        Tuple[float, float, float]
            Maximum gain per channel.
        """

    @property
    def gamma(self) -> tuple[float, float, float]:
        """Per-channel ``(R, G, B)`` gain map encoding gamma.

        Returns
        -------
        Tuple[float, float, float]
            Encoding gamma per channel.
        """

    @property
    def offset_base(self) -> tuple[float, float, float]:
        """Per-channel ``(R, G, B)`` offset added to the base image in linear light.

        Returns
        -------
        Tuple[float, float, float]
            Base offsets per channel.
        """

    @property
    def offset_alternate(self) -> tuple[float, float, float]:
        """Per-channel ``(R, G, B)`` offset subtracted from the alternate HDR image.

        Returns
        -------
        Tuple[float, float, float]
            Alternate offsets per channel.
        """

    @property
    def headroom_base(self) -> float:
        """Base rendition HDR headroom in log2 stops.

        Returns
        -------
        :class:`float`
            Base headroom in log2 stops.
        """

    @property
    def headroom_alternate(self) -> float:
        """Alternate rendition HDR headroom in log2 stops.

        Returns
        -------
        :class:`float`
            Alternate headroom in log2 stops.
        """

    @property
    def use_base_colour(self) -> bool:
        """Whether the gain map applies in the base colour space rather than the alternate.

        Returns
        -------
        :class:`bool`
            ``True`` to apply in the base colour space.
        """

def open(
    source: str | os.PathLike[str] | Buffer,
    *,
    apply_orientation: bool = True,
    threads: int = -1,
    max_pixels: int | None = None,
    allow_truncated: bool = False,
) -> Image:
    """Open an image from a path or bytes-like buffer, reading only its header.

    Parameters
    ----------
    source: Union[str, os.PathLike, Buffer]
        Filesystem path or bytes-like object containing encoded image data.
    apply_orientation: bool
        Rotate/flip pixels according to EXIF orientation on decode, and reset
        the orientation tag in :attr:`Image.exif` to ``1``. Defaults to ``True``.
    threads: int
        Decode thread budget: ``-1`` for all CPU cores (up to ``256``), or ``1..=256``.
    max_pixels: Optional[int]
        Refuse images with ``width * height > max_pixels`` before allocating
        pixel buffers.
    allow_truncated: bool
        Keep partial pixel rows on cut-off still PNGs (zero-filling the tail).

    Returns
    -------
    :class:`Image`
        Lazily decoded image handle.

    Raises
    ------
    OSError
        ``source`` path does not exist or cannot be opened.
    TypeError
        ``source`` is not a path or :class:`Buffer`.
    ValueError
        ``threads`` is not ``-1`` or ``1..=256``.
    DecodeError
        Unsupported or corrupt image header, or image exceeds ``max_pixels``.

    Notes
    -----
    - Buffer sources are copied on ``open()``.
    - ``threads`` is honoured by JPEG XL, AVIF, HEIC, and WebP (OpenEXR uses its
      own pool; all other formats are single-threaded).
    - ``max_pixels`` is also checked per page on multi-page TIFF :meth:`Image.frame`.
    - ``allow_truncated=True`` affects still PNGs and the raw formats whose header
      states their length (farbfeld, binary netpbm, uncompressed BMP and TGA):
      rows that were cut off read as zero. Truncated JPEGs decode either way;
      other formats, animations and run-length coding still raise.
    """

def from_array(
    array: Buffer,
    mode: Mode | None = None,
    *,
    bit_depth: Literal[8, 10, 12, 16, 32] | None = None,
    palette: Buffer | None = None,
    profile: ProfileName | Buffer | Profile | None = None,
    threads: int = -1,
) -> Image:
    """Create an :class:`Image` by copying samples from a ``(H, W)`` or ``(H, W, C)`` buffer.

    Parameters
    ----------
    array: Buffer
        2D or 3D buffer of ``uint8``, ``uint16``, ``int16``, ``uint32``,
        ``int32`` or ``float32`` samples.
    mode: Optional[Mode]
        Pixel mode. When omitted, inferred from the channel count and dtype as
        ``"L"``/``"I;16"``/``"I;16S"``/``"I;32"``/``"I;32S"``/``"F"`` (one
        channel), ``"LA"``, ``"RGB"``, or ``"RGBA"``.
    bit_depth: Optional[Literal[8, 10, 12, 16, 32]]
        Explicit bit depth (``10`` or ``12`` for ``uint16`` holding low-bit samples).
    palette: Optional[Buffer]
        Required when ``mode="P"``: a ``uint8`` buffer of shape ``(1..=256, 3)``
        or ``(1..=256, 4)``.
    profile: Optional[Union[ProfileName, Buffer, Profile]]
        Optional ICC profile matching ``mode``'s colour family.
    threads: int
        Thread budget for downstream operations (``-1`` or ``1..=256``).

    Returns
    -------
    :class:`Image`
        In-memory image holding a copy of the array samples.

    Raises
    ------
    TypeError
        ``array`` or ``palette`` is not a ``uint8``, ``uint16``, ``int16``,
        ``uint32``, ``int32`` or ``float32`` :class:`Buffer`.
    ValueError
        Invalid shape or size (outside ``1..=65536``), incompatible ``mode`` /
        ``bit_depth`` / ``palette`` / ``profile``, or ``uint16`` sample exceeds
        ``(1 << bit_depth) - 1``.

    Notes
    -----
    Does not support ``"YUV"``/``"YUVA"`` directly (build RGB and call
    :meth:`Image.convert`).
    """

def new(
    mode: Mode,
    size: tuple[int, int],
    color: Color | None = None,
    *,
    bit_depth: Literal[8, 10, 12, 16, 32] = 8,
    profile: ProfileName | Buffer | Profile | None = None,
    threads: int = -1,
) -> Image:
    """Create a uniform :class:`Image` of ``size`` ``(width, height)``.

    Parameters
    ----------
    mode: Mode
        Target pixel mode (cannot be ``"P"`` or ``"YUV"``/``"YUVA"``).
    size: Tuple[int, int]
        Image ``(width, height)`` in pixels (each ``1..=65536``).
    color: Optional[Color]
        Fill colour in sample units. Defaults to zero colour channels and opaque alpha.
    bit_depth: Literal[8, 10, 12, 16, 32]
        Bits per sample (``32`` is float or a 32-bit integer mode). Ignored when
        the mode states its own width.
    profile: Optional[Union[ProfileName, Buffer, Profile]]
        Optional ICC profile matching ``mode``'s colour family.
    threads: int
        Thread budget for downstream operations (``-1`` or ``1..=256``).

    Returns
    -------
    :class:`Image`
        Uniformly filled in-memory image.

    Raises
    ------
    ValueError
        Unsupported ``mode`` (including ``"P"``), ``size`` outside ``1..=65536``,
        invalid ``bit_depth``, invalid ``color``, invalid ``profile``, or
        invalid ``threads``.

    Notes
    -----
    Use :func:`from_array` or :meth:`Image.quantize` to construct ``"P"`` images.
    """

def merge(images: Sequence[Image], mode: Mode) -> Image:
    """Combine single-channel images of identical ``size`` and ``bit_depth`` into ``mode``.

    Parameters
    ----------
    images: Sequence[Image]
        Single-channel :class:`Image` objects matching ``mode``'s channel count.
    mode: Mode
        Target mode (cannot be ``"P"`` or ``"YUV"``/``"YUVA"``).

    Returns
    -------
    :class:`Image`
        Interleaved multi-channel image.

    Raises
    ------
    ValueError
        Invalid ``mode`` (including ``"P"``), wrong number of images, non-1-channel
        input, or mismatched dimensions / bit depths.
    DecodeError
        Pixel decoding failed.
    OSError
        File read failed during lazy decode.

    Notes
    -----
    Inherits ``threads`` from ``images[0]`` and drops any ``icc_profile``.
    """

def join(
    images: Sequence[Image],
    direction: Literal["horizontal", "vertical"] = "horizontal",
    *,
    background: Color | None = None,
) -> Image:
    """Join ``images`` side-by-side (``"horizontal"``) or stacked (``"vertical"``).

    Parameters
    ----------
    images: Sequence[Image]
        Non-empty sequence of :class:`Image` objects to concatenate.
    direction: Literal["horizontal", "vertical"]
        Layout direction. Defaults to ``"horizontal"``.
    background: Optional[Color]
        Fill colour for uncovered canvas area when image sizes differ. Defaults
        to white (or all-zero CMYK).

    Returns
    -------
    :class:`Image`
        Concatenated image.

    Raises
    ------
    ValueError
        Empty ``images``, unknown ``direction``, incompatible colour spaces,
        total dimensions outside ``1..=65536``, invalid ``background``, or
        missing ``background`` for ``"LAB"``/``"XYZ"``.
    DecodeError
        Pixel decoding or conversion failed.
    OSError
        File read failed during lazy decode.

    Notes
    -----
    - Expands ``"YUV"`` and ``"P"`` to RGB, widens Gray + RGB to RGB, takes the
      union of alpha, and promotes to the maximum ``bit_depth`` across inputs.
    - Preserves ``icc_profile`` only when all inputs share identical profile
      bytes and the same colour family.
    """
