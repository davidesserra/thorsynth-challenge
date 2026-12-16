#!/usr/bin/env python3
"""Synthetic end-to-end smoke test for evaluate.py (no real patient data).

Creates a tiny dual-DIR GT + sCT, runs evaluation, checks MAE/SSIM/ROI keys.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def save(arr: np.ndarray, path: Path, dtype=np.float32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(arr.astype(dtype))
    img.SetSpacing((1.0, 1.0, 3.0))
    sitk.WriteImage(img, str(path), useCompression=True)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    td = Path(tempfile.mkdtemp(prefix="thorsynth_eval_"))
    gt = td / "gt" / "track1"
    pred = td / "input"
    out = td / "output" / "metrics.json"

    rng = np.random.default_rng(0)
    shape = (24, 32, 32)
    ct_a = rng.normal(40, 80, size=shape).astype(np.float32)
    ct_b = ct_a + rng.normal(0, 10, size=shape).astype(np.float32)
    mask = np.zeros(shape, np.uint8)
    mask[4:-4, 4:-4, 4:-4] = 1
    conf = ((np.abs(ct_a - ct_b) <= 50) & (mask > 0)).astype(np.uint8)
    sct = ct_a + rng.normal(0, 15, size=shape).astype(np.float32)
    roi = np.zeros(shape, np.uint8)
    roi[8:16, 10:20, 10:20] = 1

    save(ct_a, gt / "ct_a" / "case01.nii.gz")
    save(ct_b, gt / "ct_b" / "case01.nii.gz")
    save(mask, gt / "mask" / "case01.nii.gz", np.uint8)
    save(conf, gt / "confidence" / "case01.nii.gz", np.uint8)
    save(sct, pred / "case01.nii.gz")
    save(roi, gt / "rois_a" / "case01" / "ascending_aorta.nii.gz", np.uint8)
    save(roi, gt / "rois_b" / "case01" / "ascending_aorta.nii.gz", np.uint8)

    cmd = [
        sys.executable,
        str(root / "evaluation" / "evaluate.py"),
        "--gt-root",
        str(gt),
        "--pred-root",
        str(pred),
        "--out",
        str(out),
        "--track",
        "1",
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(root / "evaluation"))
    payload = json.loads(out.read_text())
    c = payload["cases"]["case01"]
    assert payload["n_cases_ok"] == 1
    assert np.isfinite(c["mae"]) and np.isfinite(c["ssim"]) and np.isfinite(c["abs_me"])
    assert "ascending_aorta_mean_abs_err" in c
    print("SMOKE OK", out)
    print(
        f"  mae={c['mae']:.3f} |me|={c['abs_me']:.3f} ssim={c['ssim']:.4f} "
        f"psnr={c['psnr']:.2f} pearson={c['pearson']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
