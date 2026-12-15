#!/usr/bin/env python3
"""Participant helper: verify sCT geometry against the input MRI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.cli import check_submission_geometry_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(check_submission_geometry_main())
