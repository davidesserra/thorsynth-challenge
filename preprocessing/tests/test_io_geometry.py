from __future__ import annotations

from pathlib import Path

import pytest
import SimpleITK as sitk

from thorsynth_pp.geometry import (
    assert_geometries_match,
    geometries_match,
    get_geometry,
    nearly_isotropic,
)
from thorsynth_pp.io import read_image, save_image


def test_get_geometry(synthetic_mri):
    g = get_geometry(synthetic_mri)
    assert g["size"] == (48, 40, 32)
    assert g["spacing"] == (1.5, 1.5, 3.0)
    assert g["dimension"] == 3


def test_geometries_match_and_mismatch(synthetic_mri, synthetic_ct, shifted_ct):
    assert geometries_match(synthetic_mri, synthetic_ct)
    assert not geometries_match(synthetic_mri, shifted_ct)
    with pytest.raises(ValueError, match="Geometry mismatch"):
        assert_geometries_match(synthetic_mri, shifted_ct, name_a="MRI", name_b="CT")


def test_nearly_isotropic_false(synthetic_mri):
    assert not nearly_isotropic(synthetic_mri, target_spacing=1.0)


def test_roundtrip_nifti(tmp_path: Path, synthetic_ct):
    out = tmp_path / "ct.nii.gz"
    save_image(synthetic_ct, out, dtype="int16")
    loaded = read_image(out)
    assert geometries_match(synthetic_ct, loaded)
    arr = sitk.GetArrayViewFromImage(loaded)
    assert arr.min() >= -1000
