#!/usr/bin/env python3
"""Batch evaluation for ThorSynth — Codabench specification.

Official design (https://www.codabench.org/competitions/18768/):

  * Two tracks ranked independently (Track 1 Br40 / Track 2 Bl60).
  * Two deformable references DIR A and DIR B; each metric is averaged over both.
  * Global metrics inside track_mask ∩ confidence_mask (where A and B agree):
      ranking: MAE, ME (ranked as |ME|), SSIM
      report only: PSNR, Pearson
  * ROI: |Δmean|, |Δp10|, |Δp50|, |Δp90|; plus registration-free variant.

Expected GT layout::

  ground_truth/track1/   # or track2/
    ct_a/<case>.nii.gz
    ct_b/<case>.nii.gz
    mask/<case>.nii.gz              # Track 1: body overlap; Track 2: lung
    confidence/<case>.nii.gz        # optional; else built with --hu-tol
    rois_a/<case>/<roi>.nii.gz      # optional
    rois_b/<case>/<roi>.nii.gz
    rois_indep_ct/<case>/<roi>.nii.gz    # optional registration-free CT ROIs
    # sCT-independent ROIs are under --indep-pred-roi-root if provided

  input/<case>.nii.gz               # submitted sCT

Usage::

  python evaluate.py \\
    --gt-root ground_truth/track1 \\
    --pred-root input \\
    --out output/metrics.json \\
    --track 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent
for _cand in (_ROOT.parent / "metrics" / "functions", _ROOT.parent / "thorsynth-metrics" / "functions"):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand.parent))
        break

from functions.confidence import build_confidence_mask, evaluation_mask  # noqa: E402
from functions.image_metrics import ImageMetrics, average_scores  # noqa: E402
from functions.roi_metrics import ROIMetrics, intersect_roi_masks  # noqa: E402

from io_utils import assert_same_geometry, read_array


def _find_case_file(folder: Path, case_id: str) -> Path:
    for ext in (".nii.gz", ".nii", ".mha", ".nrrd"):
        p = folder / f"{case_id}{ext}"
        if p.is_file():
            return p
    matches = list(folder.glob(f"{case_id}.*"))
    if not matches:
        raise FileNotFoundError(f"No volume for case {case_id} in {folder}")
    return matches[0]


def _load_rois(roi_root: Path, case_id: str) -> Dict[str, np.ndarray]:
    case_dir = roi_root / case_id
    if not case_dir.is_dir():
        return {}
    out: Dict[str, np.ndarray] = {}
    for p in case_dir.glob("*.nii*"):
        name = p.name.replace(".nii.gz", "").replace(".nii", "")
        arr, _ = read_array(p)
        out[name] = arr
    return out


def aggregate(values: List[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
            "p25": None,
            "p75": None,
            "n": 0,
        }
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "n": int(arr.size),
    }


def score_case(
    case_id: str,
    pred_path: Path,
    ct_a_path: Path,
    ct_b_path: Path,
    track_mask_path: Path,
    confidence_path: Optional[Path],
    rois_a_root: Optional[Path],
    rois_b_root: Optional[Path],
    indep_ct_roi_root: Optional[Path],
    indep_pred_roi_root: Optional[Path],
    image_eval: ImageMetrics,
    roi_eval: ROIMetrics,
    hu_tol: float,
) -> Dict[str, float]:
    pred, pred_img = read_array(pred_path)
    ct_a, a_img = read_array(ct_a_path)
    ct_b, b_img = read_array(ct_b_path)
    track_mask, m_img = read_array(track_mask_path)

    assert_same_geometry(a_img, pred_img, f"{case_id} prediction")
    assert_same_geometry(a_img, b_img, f"{case_id} ct_b")
    assert_same_geometry(a_img, m_img, f"{case_id} track mask")

    if confidence_path is not None and confidence_path.is_file():
        conf, c_img = read_array(confidence_path)
        assert_same_geometry(a_img, c_img, f"{case_id} confidence")
    else:
        conf = build_confidence_mask(ct_a, ct_b, track_mask, hu_tol=hu_tol)

    eval_m = evaluation_mask(track_mask, conf)

    # Global metrics vs each reference, then average
    s_a = image_eval.score_patient(ct_a, pred, eval_m)
    s_b = image_eval.score_patient(ct_b, pred, eval_m)
    scores = average_scores([s_a, s_b])

    # Inter-reference disagreement on the same metrics (for tie thresholds)
    disagree = {
        "ref_disagree_mae": float(abs(s_a["mae"] - s_b["mae"])),
        "ref_disagree_abs_me": float(abs(s_a["abs_me"] - s_b["abs_me"])),
        "ref_disagree_ssim": float(abs(s_a["ssim"] - s_b["ssim"])),
    }
    scores.update(disagree)

    # ROI registration-dependent: intersect A∩B segmentations, score vs each ref, average
    if rois_a_root is not None and rois_b_root is not None:
        ra = _load_rois(rois_a_root, case_id)
        rb = _load_rois(rois_b_root, case_id)
        if ra and rb:
            rois = intersect_roi_masks(ra, rb, names=roi_eval.roi_names)
            roi_a = roi_eval.score_patient(ct_a, pred, rois, eval_mask=eval_m)
            roi_b = roi_eval.score_patient(ct_b, pred, rois, eval_mask=eval_m)
            scores.update(average_scores([roi_a, roi_b]))

    # ROI registration-free variant
    if indep_ct_roi_root is not None and indep_pred_roi_root is not None:
        # Prefer CT-A as the "real CT" distribution for the independent path
        g_rois = _load_rois(indep_ct_roi_root, case_id)
        p_rois = _load_rois(indep_pred_roi_root, case_id)
        if g_rois and p_rois:
            scores.update(
                roi_eval.score_independent(ct_a, pred, g_rois, p_rois)
            )

    return scores


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-root", type=Path, required=True)
    ap.add_argument("--pred-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--track", default="1", help="1/br40 or 2/bl60")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument(
        "--hu-tol",
        type=float,
        default=50.0,
        help="|CT_A-CT_B| tolerance (HU) when building confidence if not provided",
    )
    ap.add_argument(
        "--indep-pred-roi-root",
        type=Path,
        default=None,
        help="Optional folder of sCT-independent ROI masks (registration-free ROI)",
    )
    args = ap.parse_args(argv)

    ct_a_dir = args.gt_root / "ct_a"
    ct_b_dir = args.gt_root / "ct_b"
    mask_dir = args.gt_root / "mask"
    conf_dir = args.gt_root / "confidence"
    rois_a = args.gt_root / "rois_a"
    rois_b = args.gt_root / "rois_b"
    indep_ct = args.gt_root / "rois_indep_ct"

    # Backward-compatible single-CT layout (ct/ + mask/) → treat as A=B
    if not ct_a_dir.is_dir() and (args.gt_root / "ct").is_dir():
        ct_a_dir = args.gt_root / "ct"
        ct_b_dir = args.gt_root / "ct"
        print("NOTE: single ct/ layout — dual-DIR averaging disabled (A=B)")

    if not ct_a_dir.is_dir() or not mask_dir.is_dir():
        raise SystemExit(f"Expected {ct_a_dir} and {mask_dir}")
    if not ct_b_dir.is_dir():
        raise SystemExit(f"Expected {ct_b_dir}")

    if args.cases:
        case_ids = list(args.cases)
    else:
        case_ids = sorted(
            {
                p.name.replace(".nii.gz", "").replace(".nii", "").replace(".mha", "")
                for p in args.pred_root.iterdir()
                if p.is_file() and not p.name.startswith(".")
            }
        )

    image_eval = ImageMetrics()
    roi_eval = ROIMetrics(track=args.track)

    per_case: Dict[str, Dict[str, float]] = {}
    errors: Dict[str, str] = {}
    for case_id in case_ids:
        try:
            conf_path = None
            if conf_dir.is_dir():
                try:
                    conf_path = _find_case_file(conf_dir, case_id)
                except FileNotFoundError:
                    conf_path = None
            scores = score_case(
                case_id,
                _find_case_file(args.pred_root, case_id),
                _find_case_file(ct_a_dir, case_id),
                _find_case_file(ct_b_dir, case_id),
                _find_case_file(mask_dir, case_id),
                conf_path,
                rois_a if rois_a.is_dir() else None,
                rois_b if rois_b.is_dir() else None,
                indep_ct if indep_ct.is_dir() else None,
                args.indep_pred_roi_root,
                image_eval,
                roi_eval,
                args.hu_tol,
            )
            per_case[case_id] = scores
            print(
                f"OK {case_id}: mae={scores.get('mae'):.3f} "
                f"|me|={scores.get('abs_me'):.3f} ssim={scores.get('ssim'):.4f}"
            )
        except Exception as exc:  # noqa: BLE001
            errors[case_id] = str(exc)
            print(f"FAIL {case_id}: {exc}")

    metric_names = sorted({k for s in per_case.values() for k in s})
    aggregates: Dict[str, Any] = {
        name: aggregate([per_case[c][name] for c in per_case if name in per_case[c]])
        for name in metric_names
    }

    # Mean inter-reference disagreement across cases (for ranking ties)
    ref_disagree = {
        k: aggregates[k]["mean"]
        for k in ("ref_disagree_mae", "ref_disagree_abs_me", "ref_disagree_ssim")
        if k in aggregates and aggregates[k]["mean"] is not None
    }

    payload = {
        "track": str(args.track),
        "ranking_metrics": ["mae", "abs_me", "ssim"],
        "report_only_metrics": ["psnr", "pearson"],
        "n_cases_ok": len(per_case),
        "n_cases_failed": len(errors),
        "cases": per_case,
        "errors": errors,
        "aggregates": aggregates,
        "ref_disagreement": ref_disagree,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
