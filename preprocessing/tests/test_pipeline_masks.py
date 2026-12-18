"""Pipeline masks, finalize and the participants' overlap-mask script on synthetic volumes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from thorsynth_pp.masks import ct_target, mri_fov_mask, mri_mask, overlap_mask

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem.replace("0", "s0"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(a: np.ndarray, ref: sitk.Image, path: Path) -> None:
    img = sitk.GetImageFromArray(a)
    img.CopyInformation(ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))


def _read(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def test_mri_fov_mask_drops_edge_slices():
    body = np.zeros((20, 4, 4), bool)
    body[5:15] = True
    fov = mri_fov_mask(body, edge_slices=3)
    assert np.flatnonzero(fov.any(axis=(1, 2))).tolist() == list(range(8, 12))


def test_mri_and_overlap_mask():
    body = np.array([1, 1, 1, 0], np.uint8)
    fov = np.array([0, 1, 1, 1], np.uint8)
    ct_body = np.array([1, 0, 1, 1], np.uint8)
    m = mri_mask(body, fov)
    assert m.tolist() == [False, True, True, False]
    assert overlap_mask(m, ct_body).tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        overlap_mask(m, ct_body[:3])


def test_ct_target():
    ct = np.array([-3000.0, 10.4, 5000.0, 40.0])
    assert ct_target(ct).tolist() == [-1024, 10, 3071, 40]
    assert ct_target(ct, np.array([1, 1, 1, 0])).tolist() == [-1024, 10, 3071, -1024]
    assert ct_target(ct).dtype == np.int16


@pytest.fixture
def work(tmp_path: Path, synthetic_mri: sitk.Image) -> Path:
    """Fake case work dir: outputs of 01_prepare and 02_register on the MRI grid."""
    ref = sitk.Cast(synthetic_mri, sitk.sitkInt16)  # native MRIs are integer
    shape = sitk.GetArrayViewFromImage(ref).shape  # (32, 40, 48)
    w = tmp_path / "work"
    w.mkdir()
    sitk.WriteImage(ref, str(w / "mri.nii.gz"))
    body = np.zeros(shape, np.uint8)
    body[8:24, 10:30, 12:36] = 1
    _write(body, ref, w / "mri_body.nii.gz")
    _write(mri_fov_mask(body.astype(bool), 3).astype(np.uint8), ref, w / "mri_fov.nii.gz")
    ct_body = np.zeros(shape, np.uint8)
    ct_body[8:24, 10:30, 20:40] = 1  # CT body only partly overlaps the MRI body
    _write(ct_body, ref, w / "out" / "ct_body_rig.nii.gz")
    ct = np.full(shape, 50.0, np.float32)
    _write(ct, ref, w / "out" / "ct_br40_rig.nii.gz")
    _write(ct, ref, w / "out" / "ct_bl60_rig.nii.gz")
    return w


@pytest.mark.parametrize("no_masking", [False, True])
def test_finalize(work: Path, no_masking: bool):
    finalize = _load(SCRIPTS / "organizers" / "03_finalize.py")
    argv = ["--case", str(work), "--margin-mm", "6"] + (["--no-ct-masking"] if no_masking else [])
    assert finalize.main(argv) == 0
    out = work / "final" / "rig"

    mri_in, mri_out = sitk.ReadImage(str(work / "mri.nii.gz")), sitk.ReadImage(str(out / "mri.nii.gz"))
    assert mri_out.GetPixelID() == mri_in.GetPixelID()  # pixel type kept
    # body z 11..20 after FOV (3 edge slices), y 10..29, x 12..35; margin 2 z, 4 y/x voxels
    assert mri_out.GetSize() == (24 + 8, 20 + 8, 10 + 4)
    assert np.allclose(mri_out.GetOrigin(), mri_in.TransformIndexToPhysicalPoint([8, 6, 9]))

    names = ["mri", "mri_mask", "overlap_mask", "ct_br40", "ct_bl60"]
    imgs = {n: sitk.ReadImage(str(out / f"{n}.nii.gz")) for n in names}
    for img in imgs.values():
        assert img.GetSize() == mri_out.GetSize()
        assert np.allclose(img.GetOrigin(), mri_out.GetOrigin())

    m, o = _read(out / "mri_mask.nii.gz") > 0, _read(out / "overlap_mask.nii.gz") > 0
    assert o.sum() < m.sum() and not (o & ~m).any()
    for k in ("ct_br40", "ct_bl60"):
        ct = _read(out / f"{k}.nii.gz")
        assert ct.dtype == np.int16
        assert (ct[o] == 50).all()
        assert (ct[~o] == (50 if no_masking else -1024)).all()


def test_make_overlap_mask(tmp_path: Path, work: Path):
    script = _load(SCRIPTS / "participants" / "make_overlap_mask.py")
    w = work
    ref = sitk.ReadImage(str(w / "mri.nii.gz"))
    mm = mri_mask(_read(w / "mri_body.nii.gz"), _read(w / "mri_fov.nii.gz")).astype(np.uint8)
    _write(mm, ref, w / "mri_mask.nii.gz")
    out = tmp_path / "pairs"
    assert script.main(["--mri-mask", str(w / "mri_mask.nii.gz"),
                        "--ct-body", str(w / "out" / "ct_body_rig.nii.gz"),
                        "--ct", str(w / "out" / "ct_br40_rig.nii.gz"), "--out-dir", str(out)]) == 0
    o = _read(out / "overlap_mask.nii.gz") > 0
    assert np.array_equal(o, overlap_mask(mm, _read(w / "out" / "ct_body_rig.nii.gz")))
    ct = _read(out / "ct_br40_rig.nii.gz")
    assert (ct[o] == 50).all() and (ct[~o] == -1024).all()


def test_make_overlap_mask_rejects_other_grid(tmp_path: Path, work: Path, shifted_ct: sitk.Image):
    script = _load(SCRIPTS / "participants" / "make_overlap_mask.py")
    other = tmp_path / "ct_body_other.nii.gz"
    sitk.WriteImage(sitk.Cast(shifted_ct > 0, sitk.sitkUInt8), str(other))
    with pytest.raises(SystemExit):
        script.main(["--mri-mask", str(work / "mri_body.nii.gz"), "--ct-body", str(other),
                     "--out-dir", str(tmp_path / "x")])
