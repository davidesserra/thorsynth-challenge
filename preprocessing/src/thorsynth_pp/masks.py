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


# --- Masks of the recommended pipeline -------------------------------------------------
# Boolean numpy arrays in (z, y, x) order, as returned by sitk.GetArrayFromImage.
#
#   mri_mask     = MRI body AND MRI field of view           (MRI only: every split)
#   overlap_mask = mri_mask AND CT body aligned to the MRI  (training only)


def mri_fov_mask(body: np.ndarray, edge_slices: int = 3) -> np.ndarray:
    """MRI body without its first and last ``edge_slices`` axial slices (unreliable FOV edges)."""
    fov = body.copy()
    z = np.where(body.any(axis=(1, 2)))[0]
    if edge_slices > 0 and len(z) > 2 * edge_slices:
        fov[: z[0] + edge_slices] = 0
        fov[z[-1] - edge_slices + 1 :] = 0
    return fov


def mri_mask(body: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Body within the MRI field of view. Depends on the MRI only."""
    return (body > 0) & (fov > 0)


def overlap_mask(mri_mask: np.ndarray, ct_body_on_mri: np.ndarray) -> np.ndarray:
    """Where both MRI and CT have valid data.

    ``ct_body_on_mri`` is the CT body mask after the CT has been aligned to the MRI
    (rigid, deformable or your own registration) and resampled onto the MRI grid
    with nearest-neighbour interpolation.
    """
    if mri_mask.shape != ct_body_on_mri.shape:
        raise ValueError(f"shape mismatch: mri_mask {mri_mask.shape} vs CT body {ct_body_on_mri.shape}")
    return (mri_mask > 0) & (ct_body_on_mri > 0)


def ct_target(ct_hu: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """CT as a training target: int16 HU in [-1024, 3071]; -1024 outside ``mask`` if given.

    Recommended with ``mask = overlap_mask``: outside it the CT has no MRI counterpart
    (CT table, body outside either field of view). Restrict the loss to the same mask.
    """
    x = np.rint(np.clip(ct_hu.astype(np.float32), -1024, 3071))
    if mask is not None:
        x[~(mask > 0)] = -1024
    return x.astype(np.int16)
