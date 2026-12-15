"""Body / FOV mask helpers for ThorSynth preprocessing."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import SimpleITK as sitk

LOGGER = logging.getLogger(__name__)


def binary_threshold_mask(
    image: sitk.Image,
    lower: float,
    upper: float = 1e9,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Create a binary mask for voxels in [lower, upper]."""
    logger = log or LOGGER
    mask = sitk.BinaryThreshold(
        image,
        lowerThreshold=float(lower),
        upperThreshold=float(upper),
        insideValue=1,
        outsideValue=0,
    )
    mask = sitk.Cast(mask, sitk.sitkUInt8)
    logger.info("Created threshold mask in [%s, %s]", lower, upper)
    return mask


def body_mask_from_ct(
    ct: sitk.Image,
    *,
    hu_threshold: float = -200.0,
    closing_radius: int = 3,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Estimate a body outline from a CT using a simple HU threshold.

    Simple threshold-based helper. The released data use TotalSegmentator
    body masks instead (see scripts/organizers/01_prepare.py).
    """
    logger = log or LOGGER
    mask = sitk.BinaryThreshold(
        ct,
        lowerThreshold=float(hu_threshold),
        upperThreshold=5000.0,
        insideValue=1,
        outsideValue=0,
    )
    mask = sitk.BinaryMorphologicalClosing(
        mask, [closing_radius] * ct.GetDimension()
    )
    mask = sitk.BinaryFillhole(mask)
    # Keep largest connected component.
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    if stats.GetNumberOfLabels() == 0:
        logger.warning("No body component found; returning empty mask")
        return sitk.Cast(mask, sitk.sitkUInt8)

    largest = max(stats.GetLabels(), key=lambda lab: stats.GetPhysicalSize(lab))
    mask = sitk.Cast(cc == largest, sitk.sitkUInt8)
    logger.info(
        "Body mask from CT (HU threshold=%s, closing_radius=%s)",
        hu_threshold,
        closing_radius,
    )
    return mask


def body_mask_from_mri(
    mri: sitk.Image,
    *,
    relative_threshold: float = 0.1,
    closing_radius: int = 3,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Estimate a body outline from MRI using a relative intensity threshold.

    MRI intensities are arbitrary; this helper is intentionally simple and
    should be validated on ThorSynth Dixon data before use in a release.
    """
    logger = log or LOGGER
    arr = sitk.GetArrayViewFromImage(mri).astype(np.float64)
    vmax = float(np.percentile(arr, 99))
    if vmax <= 0:
        raise ValueError("MRI intensity range looks empty; cannot build body mask")
    lower = relative_threshold * vmax
    mask = sitk.BinaryThreshold(
        mri,
        lowerThreshold=lower,
        upperThreshold=1e12,
        insideValue=1,
        outsideValue=0,
    )
    mask = sitk.BinaryMorphologicalClosing(
        mask, [closing_radius] * mri.GetDimension()
    )
    mask = sitk.BinaryFillhole(mask)
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    if stats.GetNumberOfLabels() == 0:
        logger.warning("No MRI body component found; returning empty mask")
        return sitk.Cast(mask, sitk.sitkUInt8)
    largest = max(stats.GetLabels(), key=lambda lab: stats.GetPhysicalSize(lab))
    mask = sitk.Cast(cc == largest, sitk.sitkUInt8)
    logger.info(
        "Body mask from MRI (relative_threshold=%s, closing_radius=%s)",
        relative_threshold,
        closing_radius,
    )
    return mask


def fov_bbox_mask(image: sitk.Image, background_value: float = 0.0) -> sitk.Image:
    """Axis-aligned FOV mask: bounding box of non-background voxels."""
    arr = sitk.GetArrayFromImage(image)
    foreground = arr != background_value
    if not np.any(foreground):
        empty = sitk.Image(image.GetSize(), sitk.sitkUInt8)
        empty.CopyInformation(image)
        return empty

    zz, yy, xx = np.where(foreground)
    bbox = np.zeros_like(arr, dtype=np.uint8)
    bbox[zz.min() : zz.max() + 1, yy.min() : yy.max() + 1, xx.min() : xx.max() + 1] = 1
    out = sitk.GetImageFromArray(bbox)
    out.CopyInformation(image)
    return sitk.Cast(out, sitk.sitkUInt8)


def mask_image(
    image: sitk.Image,
    mask: sitk.Image,
    outside_value: float,
) -> sitk.Image:
    """Set voxels outside the mask to ``outside_value``."""
    if image.GetSize() != mask.GetSize():
        raise ValueError("image and mask must have the same size")
    return sitk.Mask(image, sitk.Cast(mask, sitk.sitkUInt8), outsideValue=float(outside_value))
