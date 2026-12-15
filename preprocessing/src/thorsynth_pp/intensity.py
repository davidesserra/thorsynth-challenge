"""Intensity helpers with explicit CT HU-safe operations."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import SimpleITK as sitk

LOGGER = logging.getLogger(__name__)


def clip_image(
    image: sitk.Image,
    lower: float,
    upper: float,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Clip intensities to [lower, upper] without changing geometry."""
    logger = log or LOGGER
    if lower > upper:
        raise ValueError(f"lower ({lower}) must be <= upper ({upper})")
    out = sitk.Clamp(image, image.GetPixelID(), float(lower), float(upper))
    logger.info("Clipped intensities to [%s, %s]", lower, upper)
    return out


def clip_ct_hu(
    ct: sitk.Image,
    lower: float = -1024.0,
    upper: float = 3071.0,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Clip a CT volume to a conventional HU display/storage range.

    This changes intensities by design. Call it only when that is intended
    for the release pipeline; do not use it as a silent default.
    """
    return clip_image(ct, lower, upper, log=log)


def shift_intensity(
    image: sitk.Image,
    shift: float,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Add a constant intensity shift."""
    logger = log or LOGGER
    out = image + float(shift)
    logger.info("Applied intensity shift of %s", shift)
    return out


def intensity_stats(image: sitk.Image, mask: Optional[sitk.Image] = None) -> dict:
    """Compute basic intensity statistics, optionally inside a mask."""
    arr = sitk.GetArrayViewFromImage(image).astype(np.float64)
    if mask is not None:
        mask_arr = sitk.GetArrayViewFromImage(mask) > 0
        if mask_arr.shape != arr.shape:
            raise ValueError("mask and image array shapes differ")
        values = arr[mask_arr]
    else:
        values = arr.ravel()

    if values.size == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "p10": None,
            "p50": None,
            "p90": None,
        }

    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p10": float(np.percentile(values, 10)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }


def hu_range_looks_like_ct(
    image: sitk.Image,
    *,
    min_hu: float = -1100.0,
    max_hu: float = 4000.0,
) -> bool:
    """Heuristic check that image intensities fall in a CT-like HU range."""
    stats = intensity_stats(image)
    if stats["min"] is None:
        return False
    return stats["min"] >= min_hu and stats["max"] <= max_hu
