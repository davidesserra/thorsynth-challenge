#!/usr/bin/env python3
"""Global image metrics for ThorSynth (Codabench spec).

Ranking metrics (per track, inside the evaluation mask):
  - mae: mean absolute HU error (lower better)
  - me:  mean signed error pred-gt (rank on |me|; closer to 0 better)
  - ssim: structural similarity (higher better)

Reported only (do not enter ranking):
  - psnr
  - pearson: Pearson correlation of HU values inside the mask

Evaluation mask = track mask ∩ confidence mask (where the two DIR references agree).
Dynamic range for PSNR/SSIM follows the full HU window used in the challenge.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class ImageMetrics:
    def __init__(
        self,
        hu_min: float = -1024.0,
        hu_max: float = 3000.0,
        ssim_win_size: int = 7,
    ):
        self.hu_min = float(hu_min)
        self.hu_max = float(hu_max)
        self.data_range = self.hu_max - self.hu_min
        self.ssim_win_size = int(ssim_win_size)

    def score_patient(
        self,
        gt: np.ndarray,
        pred: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Score one sCT against one reference CT inside ``mask`` (binary)."""
        gt = np.asarray(gt, dtype=np.float64)
        pred = np.asarray(pred, dtype=np.float64)
        if gt.shape != pred.shape:
            raise ValueError(f"shape mismatch gt{gt.shape} vs pred{pred.shape}")

        if mask is None:
            m = np.ones(gt.shape, dtype=bool)
        else:
            m = np.asarray(mask) > 0
            if m.shape != gt.shape:
                raise ValueError(f"mask shape {m.shape} vs image {gt.shape}")

        n = int(m.sum())
        if n == 0:
            return {
                "mae": float("nan"),
                "me": float("nan"),
                "abs_me": float("nan"),
                "ssim": float("nan"),
                "psnr": float("nan"),
                "pearson": float("nan"),
                "n_voxels": 0.0,
            }

        g = gt[m]
        p = pred[m]
        err = p - g

        mae = float(np.mean(np.abs(err)))
        me = float(np.mean(err))
        pearson = _pearson(g, p)
        psnr = self._psnr_masked(gt, pred, m)
        ssim = self._ssim_masked(gt, pred, m)

        return {
            "mae": mae,
            "me": me,
            "abs_me": float(abs(me)),
            "ssim": ssim,
            "psnr": psnr,
            "pearson": pearson,
            "n_voxels": float(n),
        }

    def _psnr_masked(self, gt: np.ndarray, pred: np.ndarray, m: np.ndarray) -> float:
        # skimage PSNR on full arrays after setting outside-mask to gt (zero error outside)
        g = gt.copy()
        p = pred.copy()
        g[~m] = self.hu_min
        p[~m] = self.hu_min
        # Restrict to bounding box of mask for speed / valid win
        bb = _bbox(m)
        g_bb = g[bb]
        p_bb = p[bb]
        return float(
            peak_signal_noise_ratio(g_bb, p_bb, data_range=self.data_range)
        )

    def _ssim_masked(self, gt: np.ndarray, pred: np.ndarray, m: np.ndarray) -> float:
        """SSIM on the mask bounding box; outside-mask voxels set equal (neutral)."""
        g = gt.copy()
        p = pred.copy()
        fill = float(np.mean(gt[m]))
        g[~m] = fill
        p[~m] = fill
        bb = _bbox(m)
        g_bb = g[bb]
        p_bb = p[bb]
        win = self.ssim_win_size
        # win_size must be odd and <= smallest spatial dim
        min_dim = int(min(g_bb.shape))
        if min_dim < 3:
            # degenerate: fall back to correlation-like proxy
            return _pearson(gt[m], pred[m])
        if win > min_dim:
            win = min_dim if min_dim % 2 == 1 else max(3, min_dim - 1)
        return float(
            structural_similarity(
                g_bb,
                p_bb,
                data_range=self.data_range,
                win_size=win,
            )
        )


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _bbox(mask: np.ndarray) -> Tuple[slice, ...]:
    idx = np.where(mask)
    if idx[0].size == 0:
        return tuple(slice(None) for _ in mask.shape)
    return tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)


def average_scores(scores_list: list) -> Dict[str, float]:
    """Average metric dicts (e.g. over DIR A and DIR B)."""
    if not scores_list:
        return {}
    keys = scores_list[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [s[k] for s in scores_list if k in s and np.isfinite(s[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out
