from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from thorsynth_pp.crop import crop, crop_box


def _mask_like(ref: sitk.Image, zyx_slices) -> sitk.Image:
    a = np.zeros(sitk.GetArrayViewFromImage(ref).shape, np.uint8)
    a[zyx_slices] = 1
    m = sitk.GetImageFromArray(a)
    m.CopyInformation(ref)
    return m


def test_crop_box_margin_in_mm(synthetic_mri):
    # spacing (1.5, 1.5, 3.0) mm; 6 mm margin -> 4 voxels in x/y, 2 in z
    mask = _mask_like(synthetic_mri, (slice(10, 20), slice(12, 28), slice(15, 30)))
    index, size = crop_box(mask, margin_mm=6.0)
    assert index == [11, 8, 8]
    assert size == [15 + 8, 16 + 8, 10 + 4]


def test_crop_box_clipped_to_image(synthetic_mri):
    mask = _mask_like(synthetic_mri, (slice(0, 32), slice(0, 40), slice(0, 48)))
    assert crop_box(mask, margin_mm=20.0) == ([0, 0, 0], list(synthetic_mri.GetSize()))


def test_crop_box_empty_mask(synthetic_mri):
    with pytest.raises(ValueError):
        crop_box(_mask_like(synthetic_mri, (slice(0, 0),) * 3))


@pytest.mark.parametrize("pixel", [sitk.sitkInt16, sitk.sitkUInt16, sitk.sitkFloat32])
def test_crop_keeps_values_type_and_physical_position(synthetic_mri, pixel):
    img = sitk.Cast(synthetic_mri, pixel)
    mask = _mask_like(img, (slice(10, 20), slice(12, 28), slice(15, 30)))
    box = crop_box(mask, margin_mm=6.0)
    out = crop(img, box)

    assert out.GetPixelID() == img.GetPixelID()
    assert out.GetSpacing() == img.GetSpacing()
    assert out.GetDirection() == img.GetDirection()
    assert list(out.GetSize()) == box[1]
    # first voxel of the crop sits where box index sits in the original image
    assert np.allclose(out.GetOrigin(), img.TransformIndexToPhysicalPoint(box[0]))
    (x0, y0, z0), (sx, sy, sz) = box
    expected = sitk.GetArrayViewFromImage(img)[z0:z0 + sz, y0:y0 + sy, x0:x0 + sx]
    assert np.array_equal(sitk.GetArrayViewFromImage(out), expected)
