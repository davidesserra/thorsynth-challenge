#!/usr/bin/env python3
"""ROI metrics for ThorSynth.

For each region, compare the HU distribution of the synthetic CT to the
reference CT with the absolute difference of:
  - regional mean
  - 10th, 50th and 90th percentiles

Ranking uses one score per ROI, ``roi_<name>``: the mean of those four
absolute errors. The four components are also returned separately.

Track assignment:
  Track 1 / Br40: ascending_aorta, adipose, skeletal_muscle, thymus
  Track 2 / Bl60: lung, bone
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional

import numpy as np

ROI_NAMES = (
    "lung",
    "ascending_aorta",
    "thymus",
    "bone",
    "adipose",
    "skeletal_muscle",
)

ROI_GROUPS_TRACK1 = ("ascending_aorta", "adipose", "skeletal_muscle", "thymus")
ROI_GROUPS_TRACK2 = ("lung", "bone")

ROI_COMPONENT_SUFFIXES = (
    "mean_abs_err",
    "p10_abs_err",
    "p50_abs_err",
    "p90_abs_err",
)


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


def roi_rank_score(components: Mapping[str, float], name: str) -> float:
    """Mean of the four ROI absolute errors (NaN if any is missing)."""
    vals = []
    for suf in ROI_COMPONENT_SUFFIXES:
        key = f"{name}_{suf}"
        v = components.get(key)
        if v is None or not np.isfinite(v):
            return float("nan")
        vals.append(float(v))
    return float(np.mean(vals))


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
        """Score sCT vs one reference CT inside each ROI mask.

        If ``eval_mask`` is given, each ROI is intersected with it.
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
                out[f"roi_{name}"] = float("nan")
                continue
            g_stats = _hu_summary(gt[m])
            p_stats = _hu_summary(pred[m])
            comps = _abs_diff_summaries(g_stats, p_stats, name)
            out.update(comps)
            out[f"roi_{name}"] = roi_rank_score(comps, name)
        return out

    def ranking_keys(self) -> tuple:
        """Metric keys used for ranking for this ROI set."""
        return tuple(f"roi_{n}" for n in self.roi_names)


def _nan_roi(name: str, include_n: bool = True) -> Dict[str, float]:
    out = {
        f"{name}_mean_abs_err": float("nan"),
        f"{name}_p10_abs_err": float("nan"),
        f"{name}_p50_abs_err": float("nan"),
        f"{name}_p90_abs_err": float("nan"),
        f"roi_{name}": float("nan"),
    }
    if include_n:
        out[f"n_voxels_{name}"] = 0.0
    return out
