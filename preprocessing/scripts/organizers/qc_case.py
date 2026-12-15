#!/usr/bin/env python3
"""Generate a QC overview PNG for a ThorSynth case."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.io import read_image  # noqa: E402
from thorsynth_pp.logging_utils import setup_logging  # noqa: E402
from thorsynth_pp.viz import generate_overview  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mri", required=True)
    parser.add_argument("--ct-br40", default=None)
    parser.add_argument("--ct-bl60", default=None)
    parser.add_argument("--mask", default=None)
    parser.add_argument("--output", required=True, help="Output PNG path")
    parser.add_argument("--title", default="ThorSynth QC")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    setup_logging(args.log_file)
    mri = read_image(args.mri)
    ct_br40 = read_image(args.ct_br40) if args.ct_br40 else None
    ct_bl60 = read_image(args.ct_bl60) if args.ct_bl60 else None
    mask = read_image(args.mask) if args.mask else None
    generate_overview(
        mri,
        ct_br40=ct_br40,
        ct_bl60=ct_bl60,
        mask=mask,
        output_path=args.output,
        title=args.title,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
