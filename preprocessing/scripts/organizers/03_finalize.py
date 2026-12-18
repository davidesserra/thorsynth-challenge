#!/usr/bin/env python3
"""Build the final masks, crop, and export rig/ (+ def/) on the native MRI grid.

Everything that is a model input is derived from the MRI only, so it is prepared
identically for training, validation and test cases:

    mri_mask     = mri_body AND mri_fov                    (MRI only)
    crop box     = bounding box of mri_mask + margin (mm) (MRI only)
    mri          = original MRI (not N4), cropped; values and pixel type unchanged

The CT targets (training only) are restricted to the region where both images
have valid data:

    overlap_mask = mri_mask AND ct_body_{rig|def}
    ct_*         = clipped to [-1024, 3071], -1024 outside overlap_mask
                   (recommended; --no-ct-masking keeps the values outside it)

Example:
  python scripts/organizers/03_finalize.py --case /path/to/CASE001/work
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.crop import crop, crop_box  # noqa: E402
from thorsynth_pp.masks import ct_target, mri_mask, overlap_mask  # noqa: E402


def arr(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, help="Case work directory (output of 01/02)")
    ap.add_argument("--margin-mm", type=float, default=20.0,
                    help="Crop margin around the MRI mask, in mm (default 20)")
    ap.add_argument("--final-root", default=None,
                    help="Where to write rig/ and def/ (default: <case>/final)")
    ap.add_argument("--no-ct-masking", action="store_true",
                    help="Keep CT values outside overlap_mask (default: set them to -1024, recommended)")
    args = ap.parse_args(argv)
    case = Path(args.case)
    final_root = Path(args.final_root) if args.final_root else case / "final"

    ref = sitk.ReadImage(str(case / "mri.nii.gz"))  # original pixel type, written unchanged
    mask = mri_mask(arr(case / "mri_body.nii.gz"), arr(case / "mri_fov.nii.gz"))
    mask_img = sitk.GetImageFromArray(mask.astype(np.uint8))
    mask_img.CopyInformation(ref)
    box = crop_box(mask_img, args.margin_mm)

    versions = [v for v in ("rig", "def") if (case / "out" / f"ct_br40_{v}.nii.gz").is_file()]
    if not versions:
        raise SystemExit(f"No ct_br40_rig/def found under {case / 'out'}")

    def write(volume, dtype, path: Path) -> None:
        img = volume
        if isinstance(volume, np.ndarray):
            img = sitk.GetImageFromArray(volume.astype(dtype))
            img.CopyInformation(ref)
        path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(crop(img, box), str(path), useCompression=True)

    for v in versions:
        out = final_root / v
        common = overlap_mask(mask, arr(case / "out" / f"ct_body_{v}.nii.gz"))
        ct_mask = None if args.no_ct_masking else common
        write(ref, None, out / "mri.nii.gz")
        write(mask_img, None, out / "mri_mask.nii.gz")
        write(common.astype(np.uint8), np.uint8, out / "overlap_mask.nii.gz")
        write(ct_target(arr(case / "out" / f"ct_br40_{v}.nii.gz"), ct_mask), np.int16, out / "ct_br40.nii.gz")
        bl60 = case / "out" / f"ct_bl60_{v}.nii.gz"
        if bl60.is_file():
            write(ct_target(arr(bl60), ct_mask), np.int16, out / "ct_bl60.nii.gz")
        print(f"{v}: {out}  mri_mask={int(mask.sum())}  overlap_mask={int(common.sum())}  "
              f"crop={box[1]}")

    print(f"Finalize done: {final_root}/rig/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
