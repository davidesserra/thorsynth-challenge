#!/usr/bin/env python3
"""Load NIfTI / MHA volumes for evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import SimpleITK as sitk


def read_array(path: Path) -> Tuple[np.ndarray, sitk.Image]:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)  # z, y, x
    return arr, img


def assert_same_geometry(ref: sitk.Image, other: sitk.Image, name: str) -> None:
    if ref.GetSize() != other.GetSize():
        raise ValueError(f"{name}: size mismatch {other.GetSize()} vs {ref.GetSize()}")
    if not np.allclose(ref.GetSpacing(), other.GetSpacing(), rtol=0, atol=1e-4):
        raise ValueError(f"{name}: spacing mismatch {other.GetSpacing()} vs {ref.GetSpacing()}")
