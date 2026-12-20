"""A stand-in for ``PIL.ImageOps``: ``exif_transpose``, as Pillow's."""

from __future__ import annotations

import _wfpy_stub as stub

from PIL.Image import _ORIENTATION, Image

#: ``Image.Transpose`` of each EXIF orientation, as Pillow maps them.
_METHODS = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}


def exif_transpose(image: Image, *, in_place: bool = False) -> Image | None:
    """The image turned as its EXIF orientation says, the orientation
    removed; a copy where there is none."""
    if in_place:
        raise NotImplementedError("the stand-in transposes a copy only")
    exif = image.getexif()
    method = _METHODS.get(exif.get(_ORIENTATION, 1))
    if method is None:
        return image.copy()
    stub.record("exif_transpose", orientation=exif[_ORIENTATION])
    turned = image.transpose(method)
    turned._exif = {key: value for key, value in exif.items() if key != _ORIENTATION}
    return turned
