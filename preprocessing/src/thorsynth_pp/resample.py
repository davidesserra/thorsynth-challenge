"""Resampling onto a reference grid or a target spacing."""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple, Union

import SimpleITK as sitk

LOGGER = logging.getLogger(__name__)

InterpolatorName = str

_INTERPOLATORS = {
    "nearest": sitk.sitkNearestNeighbor,
    "linear": sitk.sitkLinear,
    "bspline": sitk.sitkBSpline,
    "gaussian": sitk.sitkGaussian,
}


def _get_interpolator(name: InterpolatorName):
    key = name.lower()
    if key not in _INTERPOLATORS:
        raise ValueError(
            f"Unknown interpolator {name!r}. Choose from {sorted(_INTERPOLATORS)}"
        )
    return _INTERPOLATORS[key]


def resample_to_reference(
    image: sitk.Image,
    reference: sitk.Image,
    *,
    interpolator: InterpolatorName = "linear",
    default_value: float = 0.0,
    transform: Optional[sitk.Transform] = None,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Resample image onto the reference geometry.

    For CT Hounsfield Units prefer linear (default) unless a scientific
    decision specifies otherwise. Use nearest for masks/labels.
    """
    logger = log or LOGGER
    tfm = transform if transform is not None else sitk.Transform()

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(_get_interpolator(interpolator))
    resampler.SetDefaultPixelValue(float(default_value))
    resampler.SetTransform(tfm)
    out = resampler.Execute(image)
    logger.info(
        "Resampled to reference grid (interpolator=%s, default_value=%s)",
        interpolator,
        default_value,
    )
    return out


def resample_spacing(
    image: sitk.Image,
    new_spacing: Sequence[float] = (1.0, 1.0, 1.0),
    *,
    interpolator: InterpolatorName = "linear",
    default_value: Optional[float] = None,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Resample an image to a new voxel spacing, keeping origin/direction."""
    logger = log or LOGGER
    if len(new_spacing) != image.GetDimension():
        raise ValueError(
            f"new_spacing length {len(new_spacing)} does not match "
            f"image dimension {image.GetDimension()}"
        )

    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(osz * osp / nsp))
        for osz, osp, nsp in zip(original_size, original_spacing, new_spacing)
    ]

    fill = float(image.GetPixelIDValue() if default_value is None else default_value)

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([float(s) for s in new_spacing])
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(_get_interpolator(interpolator))
    resampler.SetDefaultPixelValue(fill)
    out = resampler.Execute(image)
    logger.info("Resampled spacing %s -> %s (size %s)", original_spacing, tuple(new_spacing), new_size)
    return out


def make_isotropic_reference(
    image: sitk.Image,
    spacing_mm: float = 1.0,
    *,
    interpolator: InterpolatorName = "linear",
    default_value: Optional[float] = None,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Create a version of ``image`` on an isotropic grid of spacing_mm."""
    dim = image.GetDimension()
    return resample_spacing(
        image,
        new_spacing=(spacing_mm,) * dim,
        interpolator=interpolator,
        default_value=default_value,
        log=log,
    )


def apply_transform(
    image: sitk.Image,
    transform: sitk.Transform,
    reference: sitk.Image,
    *,
    interpolator: InterpolatorName = "linear",
    default_value: float = 0.0,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Apply a spatial transform while resampling onto a reference grid."""
    return resample_to_reference(
        image,
        reference,
        interpolator=interpolator,
        default_value=default_value,
        transform=transform,
        log=log,
    )
