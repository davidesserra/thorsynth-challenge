#!/usr/bin/env python3
"""Build the final masks, crop, and export rig/ (+ def/) on the native MRI grid.

Everything that is a model input is derived from the MRI only, so it is prepared
identically for training, validation and test cases:

    mri_mask     = mri_body AND mri_fov                    (MRI only)
    crop box     = bounding box of mri_mask + margin (mm) (MRI only)
    mri          = original MRI (not N4), cropped, intensities unchanged

The CT targets (training only) are restricted to the region where both images
have valid data:

    overlap_mask = mri_mask AND ct_body_{rig|def}
    ct_*         = clipped to [-1024, 3071], -1024 outside overlap_mask

Example:
  python scripts/organizers/03_finalize.py --case /path/to/CASE001/work
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def arr(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def mri_crop_box(mask: np.ndarray, spacing_xyz, margin_mm: float):
    """Bounding box (numpy z,y,x slices) of ``mask`` plus ``margin_mm`` per axis."""
    idx = np.argwhere(mask)
    if idx.size == 0:
        raise SystemExit("MRI mask is empty — check mri_body / mri_fov")
    margin = np.ceil(margin_mm / np.asarray(spacing_xyz, dtype=float)[::-1]).astype(int)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), lo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, help="Case work directory (output of 01/02)")
    ap.add_argument("--margin-mm", type=float, default=20.0,
                    help="Crop margin around the MRI mask, in mm (default 20)")
    ap.add_argument("--final-root", default=None,
                    help="Where to write rig/ and def/ (default: <case>/final)")
    args = ap.parse_args(argv)
    case = Path(args.case)
    final_root = Path(args.final_root) if args.final_root else case / "final"

    ref = sitk.ReadImage(str(case / "mri.nii.gz"))
    mri = sitk.GetArrayFromImage(ref).astype(np.float32)
    mask = (arr(case / "mri_body.nii.gz") > 0) & (arr(case / "mri_fov.nii.gz") > 0)
    sl, lo = mri_crop_box(mask, ref.GetSpacing(), args.margin_mm)
    # numpy index is z,y,x; SimpleITK index is x,y,z
    origin = ref.TransformIndexToPhysicalPoint([int(v) for v in lo[::-1]])

    versions = [v for v in ("rig", "def") if (case / "out" / f"ct_br40_{v}.nii.gz").is_file()]
    if not versions:
        raise SystemExit(f"No ct_br40_rig/def found under {case / 'out'}")

    def write(volume: np.ndarray, dtype, path: Path) -> None:
        img = sitk.GetImageFromArray(volume[sl].astype(dtype))
        img.SetSpacing(ref.GetSpacing())
        img.SetDirection(ref.GetDirection())
        img.SetOrigin(origin)
        path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(img, str(path), useCompression=True)

    def ct(path: Path, common: np.ndarray) -> np.ndarray:
        x = np.rint(np.clip(arr(path).astype(np.float32), -1024, 3071))
        x[~common] = -1024
        return x

    for v in versions:
        out = final_root / v
        common = mask & (arr(case / "out" / f"ct_body_{v}.nii.gz") > 0)
        write(mri, np.float32, out / "mri.nii.gz")
        write(mask.astype(np.uint8), np.uint8, out / "mri_mask.nii.gz")
        write(common.astype(np.uint8), np.uint8, out / "overlap_mask.nii.gz")
        write(ct(case / "out" / f"ct_br40_{v}.nii.gz", common), np.int16, out / "ct_br40.nii.gz")
        bl60 = case / "out" / f"ct_bl60_{v}.nii.gz"
        if bl60.is_file():
            write(ct(bl60, common), np.int16, out / "ct_bl60.nii.gz")
        print(f"{v}: {out}  mri_mask={int(mask.sum())}  overlap_mask={int(common.sum())}  "
              f"crop={[s.stop - s.start for s in sl[::-1]]}")

    print(f"Finalize done: {final_root}/rig/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
