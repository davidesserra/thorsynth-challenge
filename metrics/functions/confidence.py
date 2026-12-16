#!/usr/bin/env python3
"""Confidence mask: where two DIR reference CTs agree (Codabench spec)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def build_confidence_mask(
    ct_a: np.ndarray,
    ct_b: np.ndarray,
    track_mask: Optional[np.ndarray] = None,
    hu_tol: float = 50.0,
) -> np.ndarray:
    """Binary mask where |CT_A - CT_B| <= hu_tol (and inside track_mask if given).

    Organizers may ship a precomputed confidence NIfTI instead; this helper is
    for local reproduction when only the two references are available.
    """
    if ct_a.shape != ct_b.shape:
        raise ValueError(f"reference shape mismatch {ct_a.shape} vs {ct_b.shape}")
    agree = np.abs(ct_a.astype(np.float32) - ct_b.astype(np.float32)) <= float(hu_tol)
    if track_mask is not None:
        agree = agree & (np.asarray(track_mask) > 0)
    return agree.astype(np.uint8)


def evaluation_mask(
    track_mask: np.ndarray,
    confidence: np.ndarray,
) -> np.ndarray:
    """Track mask ∩ confidence mask."""
    return ((np.asarray(track_mask) > 0) & (np.asarray(confidence) > 0)).astype(np.uint8)
