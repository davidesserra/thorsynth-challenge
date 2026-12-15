#!/usr/bin/env python3
"""Prepare native images BEFORE registration (organizer step).

Pipeline:
  - CT Br40: TotalSegmentator task ``body`` -> body mask; clip HU; set outside body to -1024
  - MRI: N4 bias correction (registration only); TotalSegmentator ``body_mr``;
    build body + FOV masks (drop edge slices)

Released training MRI remains the ORIGINAL (not N4). N4 is written only as
``mri_n4.nii.gz`` for elastix.

Example:
  python scripts/organizers/01_prepare.py \\
    --mri /path/mri.nii.gz --ct-br40 /path/ct_br40.nii.gz \\
    --out /path/to/CASE001/work --device gpu
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def to_image(arr: np.ndarray, ref: sitk.Image, dtype=np.uint8) -> sitk.Image:
    img = sitk.GetImageFromArray(arr.astype(dtype))
    img.CopyInformation(ref)
    return img


def run_totalseg(inp: str, out_dir: str, task: str, device: str, fast: bool) -> None:
    exe = shutil.which("TotalSegmentator")
    if exe is None:
        raise SystemExit(
            "TotalSegmentator not found in PATH. Install it or pass --ct-seg / --mri-seg."
        )
    cmd = [exe, "-i", inp, "-o", out_dir, "-ta", task, "--device", device]
    if fast:
        cmd.append("--fast")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_labels(seg_dir: str, names, ref: sitk.Image) -> np.ndarray:
    out = None
    for name in names:
        path = os.path.join(seg_dir, name + ".nii.gz")
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}: check the TotalSegmentator task output.")
        seg = sitk.ReadImage(path, sitk.sitkUInt8)
        same = (
            seg.GetSize() == ref.GetSize()
            and np.allclose(seg.GetSpacing(), ref.GetSpacing(), atol=1e-3)
            and np.allclose(seg.GetOrigin(), ref.GetOrigin(), atol=1e-2)
            and np.allclose(seg.GetDirection(), ref.GetDirection(), atol=1e-4)
        )
        if not same:
            print(f"  note: {name} grid differs; resampling with nearest neighbor")
            seg = sitk.Resample(
                seg, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
            )
        mask = sitk.GetArrayFromImage(seg) > 0
        out = mask if out is None else (out | mask)
    return out


def mri_n4(mri: sitk.Image, shrink: int = 4) -> sitk.Image:
    """N4 bias-field correction for registration only."""
    img = sitk.Cast(mri, sitk.sitkFloat32)
    head = sitk.OtsuThreshold(img, 0, 1, 200)
    small = sitk.Shrink(img, [shrink] * 3)
    small_mask = sitk.Shrink(head, [shrink] * 3)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([50, 50, 30])
    n4.Execute(small, small_mask)
    log_bias = n4.GetLogBiasFieldAsImage(img)
    return img / sitk.Exp(log_bias)


def mri_fov_mask(body: np.ndarray, edge_slices: int = 3) -> np.ndarray:
    """Body mask with axial edge slices removed (FOV reliability)."""
    fov = body.copy()
    z = np.where(body.any(axis=(1, 2)))[0]
    if edge_slices > 0 and len(z) > 2 * edge_slices:
        fov[: z[0] + edge_slices] = 0
        fov[z[-1] - edge_slices + 1 :] = 0
    return fov


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mri", required=True, help="Original MRI NIfTI (also kept for release)")
    p.add_argument("--ct-br40", required=True, help="Br40 / soft-kernel CT in HU")
    p.add_argument("--out", required=True, help="Work directory for this case")
    p.add_argument("--ct-seg", default=None, help="Existing TotalSegmentator body output dir (CT)")
    p.add_argument(
        "--mri-seg",
        default=None,
        help="Existing TotalSegmentator body_mr output dir (on mri_n4)",
    )
    p.add_argument("--device", default="gpu", help="gpu | gpu:X | cpu | mps")
    p.add_argument("--fast", action="store_true", help="Faster 3 mm TotalSegmentator model")
    p.add_argument("--edge-slices", type=int, default=3)
    p.add_argument(
        "--copy-mri",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy original MRI into --out as mri.nii.gz",
    )
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- CT Br40 ---
    ct_seg = args.ct_seg
    if ct_seg is None:
        ct_seg = str(out / "seg_body_ct")
        run_totalseg(args.ct_br40, ct_seg, "body", args.device, args.fast)

    ct = sitk.ReadImage(args.ct_br40, sitk.sitkFloat32)
    ct = sitk.Clamp(ct, sitk.sitkFloat32, -1024, 3071)
    body_ct = load_labels(ct_seg, ["body"], ct)
    ct_arr = sitk.GetArrayFromImage(ct)
    ct_arr[~body_ct] = -1024
    sitk.WriteImage(to_image(ct_arr, ct, np.int16), str(out / "ct_br40_clip.nii.gz"))
    sitk.WriteImage(to_image(body_ct, ct), str(out / "ct_body.nii.gz"))

    # --- MRI ---
    if args.copy_mri:
        mri_src = sitk.ReadImage(args.mri)
        sitk.WriteImage(mri_src, str(out / "mri.nii.gz"), useCompression=True)

    mri = sitk.ReadImage(args.mri, sitk.sitkFloat32)
    corr = mri_n4(mri)
    n4_path = out / "mri_n4.nii.gz"
    sitk.WriteImage(corr, str(n4_path), useCompression=True)

    mri_seg = args.mri_seg
    if mri_seg is None:
        mri_seg = str(out / "seg_body_mr")
        run_totalseg(str(n4_path), mri_seg, "body_mr", args.device, args.fast)

    body_mr = load_labels(mri_seg, ["body_trunc", "body_extremities"], mri)
    fov = mri_fov_mask(body_mr, args.edge_slices)
    sitk.WriteImage(to_image(body_mr, mri), str(out / "mri_body.nii.gz"))
    sitk.WriteImage(to_image(fov, mri), str(out / "mri_fov.nii.gz"))

    for name, mask in (("ct_body", body_ct), ("mri_body", body_mr), ("mri_fov", fov)):
        if not mask.any():
            print(f"WARNING: {name} is empty — check image and segmentation")

    print("Prepare done:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
