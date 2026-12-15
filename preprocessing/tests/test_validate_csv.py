from __future__ import annotations

from pathlib import Path

import pytest

from thorsynth_pp.csv_config import csv_to_dict
from thorsynth_pp.resample import make_isotropic_reference, resample_to_reference
from thorsynth_pp.validate import check_submission_geometry, validate_triplet
from thorsynth_pp.viz import generate_overview


def test_validate_triplet_matching(synthetic_mri, synthetic_ct):
    report = validate_triplet(
        synthetic_mri,
        synthetic_ct,
        synthetic_ct,
        require_same_ct_grid=True,
        require_mri_match=True,
    )
    assert report.ok


def test_check_submission_geometry_fail(synthetic_mri, shifted_ct):
    report = check_submission_geometry(shifted_ct, synthetic_mri)
    assert not report.ok


def test_post_resample_triplet_isotropic(synthetic_mri, synthetic_ct):
    mri_iso = make_isotropic_reference(synthetic_mri, spacing_mm=1.0)
    ct_iso = resample_to_reference(
        synthetic_ct, mri_iso, interpolator="linear", default_value=-1000.0
    )
    report = validate_triplet(
        mri_iso,
        ct_iso,
        ct_iso,
        require_mri_match=True,
        require_isotropic_mm=1.0,
    )
    assert report.ok


def test_csv_to_dict(tmp_path: Path):
    csv_path = tmp_path / "cfg.csv"
    csv_path.write_text(
        "ID,mri_path,share_transform,isotropic_mm\n"
        "A,/tmp/a.nii.gz,True,1.0\n"
        "B,/tmp/b.nii.gz,False,0\n"
    )
    rows = csv_to_dict(csv_path)
    assert rows["A"]["share_transform"] is True
    assert rows["A"]["isotropic_mm"] == 1.0
    assert rows["B"]["share_transform"] is False


def test_generate_overview(tmp_path: Path, synthetic_mri, synthetic_ct):
    out = tmp_path / "qc.png"
    generate_overview(
        synthetic_mri,
        ct_br40=synthetic_ct,
        ct_bl60=synthetic_ct,
        output_path=out,
        title="test",
    )
    assert out.is_file()
    assert out.stat().st_size > 0
