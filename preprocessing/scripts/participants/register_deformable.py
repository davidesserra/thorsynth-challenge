#!/usr/bin/env python3
"""Deformably register a released ThorSynth training pair (CT -> MRI) with elastix.

Works directly on one released training case folder:

    mri.nii.gz, ct_br40.nii.gz, ct_bl60.nii.gz, mri_mask.nii.gz, overlap_mask.nii.gz

The registration is computed on Br40 (moving) and the MRI (fixed), only inside
``overlap_mask`` (the region where both images have valid data), so the
artificial −1024 border outside it does not drive the registration. The same
deformation is then applied to Br40, Bl60 and ``overlap_mask``.

Outputs, on the same grid as the input MRI (so they pair with ``mri.nii.gz``):

    <out>/ct_br40.nii.gz       deformed Br40 (int16 HU, −1024 outside the new overlap mask)
    <out>/ct_bl60.nii.gz       deformed Bl60 (same deformation)
    <out>/overlap_mask.nii.gz  deformed overlap mask ∩ mri_mask (use it for your loss)
    <out>/elastix/             elastix log and TransformParameters.0.txt

Default parameters: configs/elastix/bspline_synthrad_TH.txt (B-spline, adapted from
SynthRAD2025). Pass ``--param`` to use your own elastix parameter file(s).
Requires elastix 5.x (``elastix`` and ``transformix`` on PATH).

Example:
  python scripts/participants/register_deformable.py \\
    --case /path/to/train/case_001 --out /path/to/my_pairs/case_001
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAM = ROOT / "configs" / "elastix" / "bspline_synthrad_TH.txt"


def run(cmd: list[str], log: Path) -> None:
    with open(log, "w") as fh:
        res = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        raise SystemExit(f"{cmd[0]} failed (exit {res.returncode}); see {log}")


def n4(mri: sitk.Image, shrink: int = 4) -> sitk.Image:
    """N4 bias-field correction, used only to help the registration."""
    img = sitk.Cast(mri, sitk.sitkFloat32)
    body = sitk.OtsuThreshold(img, 0, 1, 200)
    small = sitk.Shrink(img, [shrink] * 3)
    small_mask = sitk.Shrink(body, [shrink] * 3)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.Execute(small, small_mask)
    log_bias = corrector.GetLogBiasFieldAsImage(img)
    return img / sitk.Exp(log_bias)


def set_param(tp_text: str, key: str, value: str) -> str:
    line = f"({key} {value})"
    pattern = rf"^\({key} .*\)$"
    if re.search(pattern, tp_text, flags=re.M):
        return re.sub(pattern, line, tp_text, flags=re.M)
    return tp_text + "\n" + line + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="Released training case folder")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--param", nargs="+", default=[str(DEFAULT_PARAM)],
                    help="elastix parameter file(s), applied in order (default: B-spline)")
    ap.add_argument("--no-n4", action="store_true", help="Register on the raw MRI instead of N4-corrected")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)

    for tool in ("elastix", "transformix"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found on PATH (install elastix 5.x)")

    case, out = Path(args.case), Path(args.out)
    elx = out / "elastix"
    elx.mkdir(parents=True, exist_ok=True)
    thr = ["-threads", str(args.threads)] if args.threads else []

    mri = sitk.ReadImage(str(case / "mri.nii.gz"))
    mri_mask = sitk.ReadImage(str(case / "mri_mask.nii.gz")) > 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fixed = tmp / "fixed.nii.gz"
        sitk.WriteImage(mri if args.no_n4 else n4(mri), str(fixed))

        # 1. register Br40 -> MRI inside the overlap mask
        cmd = ["elastix", "-f", str(fixed), "-m", str(case / "ct_br40.nii.gz"),
               "-fMask", str(case / "overlap_mask.nii.gz"),
               "-mMask", str(case / "overlap_mask.nii.gz"), "-out", str(elx), *thr]
        for p in args.param:
            cmd += ["-p", p]
        print("elastix ...", flush=True)
        run(cmd, elx / "elastix_run.log")
        tp = sorted(elx.glob("TransformParameters.*.txt"),
                    key=lambda p: int(p.name.split(".")[1]))[-1]

        # 2. apply the same deformation to both CTs (as configured in the parameter file)
        warped = {}
        for k in ("br40", "bl60"):
            d = tmp / f"tx_{k}"
            d.mkdir()
            run(["transformix", "-in", str(case / f"ct_{k}.nii.gz"), "-tp", str(tp), "-out", str(d), *thr],
                d / "transformix.log")
            warped[k] = sitk.ReadImage(str(next(d.glob("result.*"))))

        # 3. warp the overlap mask with nearest-neighbour interpolation
        t = tp.read_text()
        for key, val in (("FinalBSplineInterpolationOrder", "0"), ("DefaultPixelValue", "0"),
                         ("ResultImagePixelType", '"unsigned char"')):
            t = set_param(t, key, val)
        tp_nn = tmp / "tp_nn.txt"
        tp_nn.write_text(t)
        d = tmp / "tx_mask"
        d.mkdir()
        run(["transformix", "-in", str(case / "overlap_mask.nii.gz"), "-tp", str(tp_nn), "-out", str(d), *thr],
            d / "transformix.log")
        mask = sitk.ReadImage(str(next(d.glob("result.*")))) > 0
        mask = sitk.And(sitk.Cast(mask, sitk.sitkUInt8), sitk.Cast(mri_mask, sitk.sitkUInt8))

    m = sitk.GetArrayFromImage(mask).astype(bool)
    for k, img in warped.items():
        a = np.rint(np.clip(sitk.GetArrayFromImage(img).astype(np.float32), -1024, 3071))
        a[~m] = -1024
        o = sitk.GetImageFromArray(a.astype(np.int16))
        o.CopyInformation(mri)
        sitk.WriteImage(o, str(out / f"ct_{k}.nii.gz"), useCompression=True)
    o = sitk.Cast(mask, sitk.sitkUInt8)
    o.CopyInformation(mri)
    sitk.WriteImage(o, str(out / "overlap_mask.nii.gz"), useCompression=True)
    print(f"Done: {out} (transform: {tp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
