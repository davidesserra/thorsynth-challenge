#!/usr/bin/env python3
"""ROI / opportunistic-biomarker metrics for ThorSynth (Codabench spec).

For each region the HU distribution of the sCT is compared to the reference via
the absolute difference of:
  - regional mean
  - 10th, 50th and 90th percentiles

Regions (organizer segmentations, never released to participants):
  lung, ascending_aorta, thymus, bone, adipose, skeletal_muscle

Two modes:
  1. Registration-dependent: ROI masks drawn on each reference CT (DIR A/B),
     optionally intersected across references / with the confidence mask.
  2. Registration-free (``score_independent``): sCT and real CT are segmented
     independently; only HU *distributions* are compared (no spatial overlap).
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

# Codabench / website ROI set
ROI_NAMES = (
    "lung",
    "ascending_aorta",
    "thymus",
    "bone",
    "adipose",
    "skeletal_muscle",
)

# Track defaults (website: Track1 soft-tissue / Track2 lung — ROIs still listed fully;
# evaluation can score all and leaderboard can filter).
ROI_GROUPS_TRACK1 = ("ascending_aorta", "adipose", "skeletal_muscle", "thymus")
ROI_GROUPS_TRACK2 = ("lung", "bone")


def _hu_summary(x: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(x)),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
    }


def _abs_diff_summaries(gt_stats: Dict[str, float], pred_stats: Dict[str, float], prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_mean_abs_err": abs(pred_stats["mean"] - gt_stats["mean"]),
        f"{prefix}_p10_abs_err": abs(pred_stats["p10"] - gt_stats["p10"]),
        f"{prefix}_p50_abs_err": abs(pred_stats["p50"] - gt_stats["p50"]),
        f"{prefix}_p90_abs_err": abs(pred_stats["p90"] - gt_stats["p90"]),
    }


class ROIMetrics:
    def __init__(
        self,
        track: Optional[str] = None,
        roi_names: Optional[Iterable[str]] = None,
    ):
        if roi_names is not None:
            self.roi_names = tuple(roi_names)
        elif track is None:
            self.roi_names = ROI_NAMES
        else:
            t = str(track).lower()
            if t in {"1", "br40", "track1", "mediastinal"}:
                self.roi_names = ROI_GROUPS_TRACK1
            elif t in {"2", "bl60", "track2", "lung"}:
                self.roi_names = ROI_GROUPS_TRACK2
            else:
                raise ValueError(f"Unknown track: {track}")

    def score_patient(
        self,
        gt: np.ndarray,
        pred: np.ndarray,
        roi_masks: Mapping[str, np.ndarray],
        eval_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Registration-dependent ROI scores (spatially aligned volumes).

        ``eval_mask`` typically = confidence ∩ track mask; each ROI is
        intersected with it when provided.
        """
        assert gt.shape == pred.shape
        out: Dict[str, float] = {}
        for name in self.roi_names:
            mask = roi_masks.get(name)
            if mask is None:
                out.update(_nan_roi(name))
                continue
            m = np.asarray(mask) > 0
            if eval_mask is not None:
                m = m & (np.asarray(eval_mask) > 0)
            n = int(m.sum())
            out[f"n_voxels_{name}"] = float(n)
            if n == 0:
                out.update(_nan_roi(name, include_n=False))
                continue
            g_stats = _hu_summary(gt[m])
            p_stats = _hu_summary(pred[m])
            out.update(_abs_diff_summaries(g_stats, p_stats, name))
        return out

    def score_independent(
        self,
        gt_hu: np.ndarray,
        pred_hu: np.ndarray,
        gt_roi_masks: Mapping[str, np.ndarray],
        pred_roi_masks: Mapping[str, np.ndarray],
    ) -> Dict[str, float]:
        """Registration-free ROI scores: compare HU distributions only.

        ``gt_hu`` / ``pred_hu`` need not share a grid with each other; each mask
        must match its own image.
        """
        out: Dict[str, float] = {}
        for name in self.roi_names:
            gm = gt_roi_masks.get(name)
            pm = pred_roi_masks.get(name)
            if gm is None or pm is None:
                out.update(_nan_roi(name, prefix="indep"))
                continue
            g = gt_hu[np.asarray(gm) > 0]
            p = pred_hu[np.asarray(pm) > 0]
            out[f"indep_n_voxels_gt_{name}"] = float(g.size)
            out[f"indep_n_voxels_pred_{name}"] = float(p.size)
            if g.size == 0 or p.size == 0:
                out.update(_nan_roi(name, prefix="indep", include_n=False))
                continue
            out.update(_abs_diff_summaries(_hu_summary(g), _hu_summary(p), f"indep_{name}"))
        return out


def intersect_roi_masks(
    masks_a: Mapping[str, np.ndarray],
    masks_b: Mapping[str, np.ndarray],
    names: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Keep voxels that belong to the structure in both reference segmentations."""
    names = tuple(names) if names is not None else tuple(set(masks_a) | set(masks_b))
    out: Dict[str, np.ndarray] = {}
    for name in names:
        a = masks_a.get(name)
        b = masks_b.get(name)
        if a is None or b is None:
            continue
        out[name] = ((np.asarray(a) > 0) & (np.asarray(b) > 0)).astype(np.uint8)
    return out


def _nan_roi(name: str, prefix: str = "", include_n: bool = True) -> Dict[str, float]:
    p = f"{prefix}_{name}" if prefix else name
    out = {
        f"{p}_mean_abs_err": float("nan"),
        f"{p}_p10_abs_err": float("nan"),
        f"{p}_p50_abs_err": float("nan"),
        f"{p}_p90_abs_err": float("nan"),
    }
    if include_n and not prefix:
        out[f"n_voxels_{name}"] = 0.0
    return out
