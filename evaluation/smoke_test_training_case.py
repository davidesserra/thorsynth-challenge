#!/usr/bin/env python3
"""Smoke-test evaluate.py on a *training* case without a real sCT submission.

A true leaderboard run needs an sCT. Here we only check that the scoring stack
works on real geometries:

  --mode identity  → pred = CT   (MAE / |ME| ≈ 0, SSIM ≈ 1)
  --mode noise     → pred = CT + Gaussian noise (finite non-trivial scores)

Dual DIR is simulated as CT_A = CT, CT_B = CT + small noise (or a second CT
path if you pass --ct-b). Track mask defaults to ``overlap_mask.nii.gz`` or
``body_mask.nii.gz`` in the case folder.

Example (release-like folder)::

  python evaluation/smoke_test_training_case.py \\
    --case-dir /path/to/dataset/case_018 \\
    --ct ct_br40.nii.gz \\
    --mask overlap_mask.nii.gz \\
    --mode noise
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def _save(arr: np.ndarray, ref: sitk.Image, path: Path, dtype=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        arr = arr.astype(dtype)
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref)
    sitk.WriteImage(img, str(path), useCompression=True)


def _resolve_mask(case: Path, mask_name: str | None) -> Path:
    if mask_name:
        p = case / mask_name
        if not p.is_file():
            raise SystemExit(f"Mask not found: {p}")
        return p
    for name in ("overlap_mask.nii.gz", "body_mask.nii.gz", "mask.nii.gz", "mri_mask.nii.gz"):
        p = case / name
        if p.is_file():
            return p
    raise SystemExit(f"No mask found in {case} (tried overlap/body/mask/mri_mask)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", type=Path, required=True, help="Folder with CT (+ mask)")
    ap.add_argument("--ct", default="ct_br40.nii.gz", help="Reference CT filename inside case-dir")
    ap.add_argument("--ct-b", default=None, help="Optional second DIR CT filename (else CT+noise)")
    ap.add_argument("--mask", default=None, help="Mask filename (default: overlap/body/… auto)")
    ap.add_argument("--mode", choices=("identity", "noise"), default="noise")
    ap.add_argument("--noise-sigma", type=float, default=25.0, help="HU sigma for --mode noise")
    ap.add_argument("--track", default="1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    case = args.case_dir
    ct_path = case / args.ct
    if not ct_path.is_file():
        raise SystemExit(f"CT not found: {ct_path}")
    mask_path = _resolve_mask(case, args.mask)

    ct_img = sitk.ReadImage(str(ct_path))
    ct = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    mask_img = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(mask_img)
    if ct.shape != mask.shape:
        raise SystemExit(f"CT shape {ct.shape} != mask {mask.shape}")

    rng = np.random.default_rng(args.seed)
    if args.ct_b:
        ct_b_img = sitk.ReadImage(str(case / args.ct_b))
        ct_b = sitk.GetArrayFromImage(ct_b_img).astype(np.float32)
    elif args.mode == "identity":
        # Same A/B so dual-DIR average of an exact pred stays ~0 error
        ct_b = ct.copy()
    else:
        ct_b = ct + rng.normal(0, 5.0, size=ct.shape).astype(np.float32)

    if args.mode == "identity":
        pred = ct.copy()
    else:
        pred = ct + rng.normal(0, args.noise_sigma, size=ct.shape).astype(np.float32)

    conf = ((np.abs(ct - ct_b) <= 50) & (mask > 0)).astype(np.uint8)

    root = Path(__file__).resolve().parent.parent
    td = Path(tempfile.mkdtemp(prefix="thorsynth_train_smoke_"))
    gt = td / "gt" / f"track{args.track}"
    pred_dir = td / "input"
    out = td / "metrics.json"

    _save(ct, ct_img, gt / "ct_a" / "case.nii.gz")
    _save(ct_b, ct_img, gt / "ct_b" / "case.nii.gz")
    _save(mask, mask_img, gt / "mask" / "case.nii.gz", np.uint8)
    _save(conf, ct_img, gt / "confidence" / "case.nii.gz", np.uint8)
    _save(pred, ct_img, pred_dir / "case.nii.gz")

    cmd = [
        sys.executable,
        str(root / "evaluation" / "evaluate.py"),
        "--gt-root",
        str(gt),
        "--pred-root",
        str(pred_dir),
        "--out",
        str(out),
        "--track",
        str(args.track),
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(root / "evaluation"))
    payload = json.loads(out.read_text())
    c = payload["cases"]["case"]
    print(f"SMOKE OK  mode={args.mode}  case={case}")
    print(
        f"  mae={c['mae']:.3f} |me|={c['abs_me']:.3f} ssim={c['ssim']:.4f} "
        f"psnr={c['psnr']:.2f} pearson={c['pearson']:.4f}"
    )
    if args.mode == "identity":
        assert c["mae"] < 1e-3, c
        assert c["ssim"] > 0.99, c
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
