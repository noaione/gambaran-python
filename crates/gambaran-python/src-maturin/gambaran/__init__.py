"""
gambaran
~~~~~~~~
Fast image loading for Python

:copyright: (c) 2026-present serik.at collective
:license: MPL 2.0, see LICENSE for more details.
"""

from gambaran._gambaran import (
    DecodeError,
    GainMap,
    Image,
    Plane,
    Profile,
    Transform,
    __version__,
    from_array,
    join,
    merge,
    new,
    open,
)

__all__ = [
    "DecodeError",
    "GainMap",
    "Image",
    "Plane",
    "Profile",
    "Transform",
    "__version__",
    "from_array",
    "join",
    "merge",
    "new",
    "open",
]
