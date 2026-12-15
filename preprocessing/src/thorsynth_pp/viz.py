"""Quick QC overview figures for ThorSynth cases."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

LOGGER = logging.getLogger(__name__)
PathLike = Union[str, Path]


def _mid_slices(arr: np.ndarray) -> Sequence[np.ndarray]:
    z, y, x = arr.shape
    return [
        arr[z // 2, :, :],
        arr[:, y // 2, :],
        arr[:, :, x // 2],
    ]


def _normalize_display(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr.astype(np.float32) - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def generate_overview(
    mri: sitk.Image,
    ct_br40: Optional[sitk.Image] = None,
    ct_bl60: Optional[sitk.Image] = None,
    mask: Optional[sitk.Image] = None,
    output_path: Optional[PathLike] = None,
    title: str = "ThorSynth QC",
    log: Optional[logging.Logger] = None,
) -> Path:
    """Save a simple multi-row orthogonal overview PNG."""
    logger = log or LOGGER
    if output_path is None:
        raise ValueError("output_path is required")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = [("MRI", sitk.GetArrayFromImage(mri), "gray")]
    if ct_br40 is not None:
        rows.append(("CT Br40", sitk.GetArrayFromImage(ct_br40), "gray"))
    if ct_bl60 is not None:
        rows.append(("CT Bl60", sitk.GetArrayFromImage(ct_bl60), "gray"))
    if mask is not None:
        rows.append(("Mask", sitk.GetArrayFromImage(mask), "gray"))

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9, 3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    view_names = ["Axial", "Coronal", "Sagittal"]
    for r, (label, arr, cmap) in enumerate(rows):
        slices = _mid_slices(arr)
        for c, sl in enumerate(slices):
            ax = axes[r, c]
            display = sl if label == "Mask" else _normalize_display(sl)
            ax.imshow(display, cmap=cmap, origin="lower")
            if r == 0:
                ax.set_title(view_names[c])
            if c == 0:
                ax.set_ylabel(label)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Wrote QC overview to %s", out)
    return out
