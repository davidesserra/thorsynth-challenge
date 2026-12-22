#!/usr/bin/env python3
"""Score one synthetic CT against one reference CT on the MRI grid.

Example::

  python metrics/score_local.py \\
    --ct ct_br40.nii.gz --sct sct.nii.gz --mask eval_mask.nii.gz --track 1 \\
    --rois-dir masks_case
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))

from functions.image_metrics import ImageMetrics
from functions.roi_metrics import ROIMetrics


def _read(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def _load_rois(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.glob("roi_*.nii*")):
        name = p.name.replace(".nii.gz", "").replace(".nii", "")
        if name.startswith("roi_"):
            name = name[4:]
        out[name] = _read(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct", type=Path, required=True, help="Reference CT on the MRI grid")
    ap.add_argument("--sct", type=Path, required=True, help="Synthetic CT on the MRI grid")
    ap.add_argument("--mask", type=Path, required=True, help="Evaluation mask (body or lung)")
    ap.add_argument("--track", required=True, help="1/br40 or 2/bl60")
    ap.add_argument("--rois-dir", type=Path, default=None, help="Folder with roi_*.nii.gz")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output")
    args = ap.parse_args()

    ct = _read(args.ct)
    sct = _read(args.sct)
    mask = _read(args.mask)
    scores = ImageMetrics().score_patient(ct, sct, mask)

    if args.rois_dir is not None:
        roi_masks = _load_rois(args.rois_dir)
        scores.update(ROIMetrics(track=args.track).score_patient(ct, sct, roi_masks, eval_mask=mask))

    text = json.dumps(scores, indent=2)
    if args.out is not None:
        args.out.write_text(text)
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
