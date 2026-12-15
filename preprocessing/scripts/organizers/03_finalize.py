#!/usr/bin/env python3
"""Build final masks, crop, and export rig/ + def/ on the native MRI grid.

Final body mask (per version) =
    mri_body  AND  mri_fov  AND  ct_body_{rig|def}

This intersects MRI and CT FOV/body so metrics use the common valid region.

Outside the mask: CT = -1024, MRI = 0.
Training release uses ``final/rig/`` with the ORIGINAL MRI (not N4).

Example:
  python scripts/organizers/03_finalize.py --case /path/to/CASE001/work
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def arr(path: str) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, help="Case work directory (output of 01/02)")
    ap.add_argument("--margin", type=int, default=10, help="Crop margin in voxels")
    ap.add_argument(
        "--mri-name",
        default="mri.nii.gz",
        help="MRI file to export (default: original mri.nii.gz, not N4)",
    )
    ap.add_argument(
        "--final-root",
        default=None,
        help="Where to write final/ (default: <case>/final)",
    )
    args = ap.parse_args(argv)
    case = Path(args.case)
    final_root = Path(args.final_root) if args.final_root else case / "final"

    mri_path = case / args.mri_name
    if not mri_path.is_file():
        mri_path = case / "mri_n4.nii.gz"
        print(f"WARNING: falling back to {mri_path.name}")
    ref = sitk.ReadImage(str(mri_path))
    mri = sitk.GetArrayFromImage(ref).astype(np.float32)
    body = arr(str(case / "mri_body.nii.gz")) > 0
    fov = arr(str(case / "mri_fov.nii.gz")) > 0

    versions = [
        v
        for v in ("rig", "def")
        if (case / "out" / f"ct_br40_{v}.nii.gz").is_file()
    ]
    if not versions:
        raise SystemExit(f"No ct_br40_rig/def found under {case / 'out'}")

    masks = {
        v: body & fov & (arr(str(case / "out" / f"ct_body_{v}.nii.gz")) > 0)
        for v in versions
    }

    union = np.any(np.stack(list(masks.values())), axis=0)
    idx = np.argwhere(union)
    if idx.size == 0:
        raise SystemExit("Final mask union is empty — check body/FOV masks")
    lo = np.maximum(idx.min(0) - args.margin, 0)
    hi = np.minimum(idx.max(0) + args.margin + 1, union.shape)
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    # numpy argwhere is z,y,x; SimpleITK index is x,y,z
    origin = ref.TransformIndexToPhysicalPoint([int(v) for v in lo[::-1]])

    def write(volume, mask, outside, dtype, path: Path) -> None:
        x = volume.copy()
        x[~mask] = outside
        img = sitk.GetImageFromArray(x[sl].astype(dtype))
        img.SetSpacing(ref.GetSpacing())
        img.SetDirection(ref.GetDirection())
        img.SetOrigin(origin)
        path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(img, str(path), useCompression=True)

    for v in versions:
        out = final_root / v
        out.mkdir(parents=True, exist_ok=True)
        m = masks[v]
        write(mri, m, 0, np.float32, out / "mri.nii.gz")
        write(
            np.clip(arr(str(case / "out" / f"ct_br40_{v}.nii.gz")), -1024, 3071),
            m,
            -1024,
            np.int16,
            out / "ct_br40.nii.gz",
        )
        bl60 = case / "out" / f"ct_bl60_{v}.nii.gz"
        if bl60.is_file():
            write(
                np.clip(arr(str(bl60)), -1024, 3071),
                m,
                -1024,
                np.int16,
                out / "ct_bl60.nii.gz",
            )
        write(m.astype(np.uint8), m, 0, np.uint8, out / "body_mask.nii.gz")
        print(f"{v}: {out}  mask voxels={int(m.sum())}")

    print("Finalize done. Training release candidates are under final/rig/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
