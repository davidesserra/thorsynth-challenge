"""MRI crop used for every split.

The crop box depends on the MRI mask only (bounding box + margin in mm), so the
training MRIs cropped by participants and the validation/test MRIs cropped by the
organizers are prepared by the same code. Cropping keeps the original voxel values,
pixel type, spacing and direction; only size and origin change.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def crop_box(mask: sitk.Image, margin_mm: float = 20.0) -> tuple[list[int], list[int]]:
    """Bounding box of ``mask`` plus ``margin_mm`` per axis, clipped to the image.

    Returns ``(index, size)`` in SimpleITK (x, y, z) order.
    """
    idx = np.argwhere(sitk.GetArrayViewFromImage(mask) > 0)[:, ::-1]  # -> x, y, z
    if idx.size == 0:
        raise ValueError("Empty MRI mask: cannot compute the crop box")
    margin = np.ceil(margin_mm / np.asarray(mask.GetSpacing(), float)).astype(int)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.GetSize())
    return [int(v) for v in lo], [int(v) for v in hi - lo]


def crop(image: sitk.Image, box: tuple[list[int], list[int]]) -> sitk.Image:
    """Crop ``image`` to ``box`` (from :func:`crop_box`), keeping pixel type and geometry."""
    index, size = box
    return sitk.RegionOfInterest(image, size=size, index=index)
