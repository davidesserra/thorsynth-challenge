"""Shared fixtures: synthetic volumes only (no patient data)."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk


def _sphere_mask(shape, center, radius):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= radius**2


@pytest.fixture
def synthetic_mri() -> sitk.Image:
    arr = np.zeros((32, 40, 48), dtype=np.float32)
    arr[_sphere_mask(arr.shape, (16, 20, 24), 10)] = 200.0
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.5, 1.5, 3.0))
    img.SetOrigin((10.0, 20.0, 30.0))
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return img


@pytest.fixture
def synthetic_ct(synthetic_mri: sitk.Image) -> sitk.Image:
    arr = np.full(sitk.GetArrayFromImage(synthetic_mri).shape, -1000.0, dtype=np.float32)
    arr[_sphere_mask(arr.shape, (16, 20, 24), 10)] = 50.0
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(synthetic_mri)
    return img


@pytest.fixture
def shifted_ct(synthetic_ct: sitk.Image) -> sitk.Image:
    """CT on a different origin (same spacing/size) for geometry tests."""
    img = sitk.Image(synthetic_ct)
    origin = list(synthetic_ct.GetOrigin())
    origin[0] += 5.0
    img.SetOrigin(origin)
    return img
