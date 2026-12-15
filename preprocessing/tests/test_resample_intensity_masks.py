from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from thorsynth_pp.geometry import geometries_match, nearly_isotropic
from thorsynth_pp.intensity import clip_ct_hu, intensity_stats
from thorsynth_pp.masks import body_mask_from_ct, body_mask_from_mri, mask_image
from thorsynth_pp.resample import make_isotropic_reference, resample_to_reference


def test_make_isotropic_reference(synthetic_mri):
    iso = make_isotropic_reference(synthetic_mri, spacing_mm=1.0, interpolator="linear")
    assert nearly_isotropic(iso, target_spacing=1.0, tol=1e-3)
    assert iso.GetOrigin() == synthetic_mri.GetOrigin()


def test_resample_to_reference_preserves_ref_geometry(synthetic_mri, synthetic_ct):
    ref = make_isotropic_reference(synthetic_mri, spacing_mm=1.0)
    out = resample_to_reference(
        synthetic_ct, ref, interpolator="linear", default_value=-1000.0
    )
    assert geometries_match(out, ref)


def test_clip_ct_hu(synthetic_ct):
    # Introduce out-of-range values
    arr = sitk.GetArrayFromImage(synthetic_ct)
    arr[0, 0, 0] = -2000
    arr[1, 1, 1] = 5000
    bad = sitk.GetImageFromArray(arr)
    bad.CopyInformation(synthetic_ct)
    clipped = clip_ct_hu(bad, lower=-1024, upper=3071)
    stats = intensity_stats(clipped)
    assert stats["min"] >= -1024
    assert stats["max"] <= 3071


def test_body_mask_from_ct(synthetic_ct):
    mask = body_mask_from_ct(synthetic_ct, hu_threshold=-200.0)
    assert mask.GetSize() == synthetic_ct.GetSize()
    assert int(sitk.GetArrayViewFromImage(mask).max()) == 1


def test_body_mask_from_mri(synthetic_mri):
    mask = body_mask_from_mri(synthetic_mri, relative_threshold=0.1)
    assert int(sitk.GetArrayViewFromImage(mask).sum()) > 0


def test_mask_image(synthetic_ct):
    mask = body_mask_from_ct(synthetic_ct)
    masked = mask_image(synthetic_ct, mask, outside_value=-1000.0)
    outside = sitk.GetArrayViewFromImage(masked)[sitk.GetArrayViewFromImage(mask) == 0]
    assert np.allclose(outside, -1000.0)
