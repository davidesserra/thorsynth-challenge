#!/usr/bin/env python3
"""Build overlap_mask (and masked CT targets) after your own registration.

Use it when you align the CTs to the MRI with your own method instead of
run_case.sh. Every input must be on the same grid (the MRI grid, cropped or not):

  --mri-mask  mri_mask.nii.gz from the pipeline (MRI body within the MRI field of view)
  --ct-body   the CT body mask (work/ct_body.nii.gz from 01_prepare.py) warped with
              YOUR transform onto the MRI grid, nearest-neighbour interpolation
  --ct        optional: your aligned CTs (e.g. Br40 and Bl60, same transform)

Outputs in --out-dir:
  overlap_mask.nii.gz   mri_mask AND aligned CT body: restrict your loss to it
  <name of each --ct>   int16 HU in [-1024, 3071], -1024 outside overlap_mask
                        (recommended; --no-ct-masking keeps the values outside it)

Example:
  python scripts/participants/make_overlap_mask.py \\
    --mri-mask final/rig/mri_mask.nii.gz --ct-body my_reg/ct_body.nii.gz \\
    --ct my_reg/ct_br40.nii.gz my_reg/ct_bl60.nii.gz --out-dir my_pairs/case_001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.geometry import geometries_match  # noqa: E402
from thorsynth_pp.masks import ct_target, overlap_mask  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mri-mask", required=True)
    ap.add_argument("--ct-body", required=True, help="CT body mask aligned to the MRI grid")
    ap.add_argument("--ct", nargs="*", default=[], help="Aligned CTs to turn into training targets")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-ct-masking", action="store_true", help="Do not set CT to -1024 outside overlap_mask")
    args = ap.parse_args(argv)

    ref = sitk.ReadImage(args.mri_mask)
    paths = [args.ct_body, *args.ct]
    images = {p: sitk.ReadImage(p) for p in paths}
    for p, img in images.items():
        if not geometries_match(ref, img, atol=1e-3):
            raise SystemExit(f"{p} is not on the grid of {args.mri_mask}: resample it onto the MRI grid first")

    common = overlap_mask(sitk.GetArrayFromImage(ref), sitk.GetArrayFromImage(images[args.ct_body]))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def write(a: np.ndarray, name: str) -> None:
        img = sitk.GetImageFromArray(a)
        img.CopyInformation(ref)
        sitk.WriteImage(img, str(out / name), useCompression=True)

    write(common.astype(np.uint8), "overlap_mask.nii.gz")
    for p in args.ct:
        write(ct_target(sitk.GetArrayFromImage(images[p]), None if args.no_ct_masking else common), Path(p).name)
    print(f"Done: {out}  overlap_mask={int(common.sum())} voxels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
