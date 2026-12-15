#!/usr/bin/env python3
"""Convert a DICOM series (or supported image file) to compressed NIfTI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.io import read_image, save_image  # noqa: E402
from thorsynth_pp.logging_utils import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="DICOM directory or image file")
    parser.add_argument("--output", required=True, help="Output .nii.gz path")
    parser.add_argument(
        "--dtype",
        choices=["float32", "int16"],
        default=None,
        help="Optional cast before writing",
    )
    parser.add_argument(
        "--image-type-token",
        default=None,
        help="Keep only DICOM files whose ImageType contains this token "
        "(e.g. W for Dixon water when contrasts are separate files)",
    )
    parser.add_argument(
        "--volume-index",
        type=int,
        default=None,
        help="If series loads as 4D (enhanced multi-frame), extract this index",
    )
    parser.add_argument(
        "--prefer-water",
        action="store_true",
        help="For 4D Dixon: pick water frame via FrameType/ImageType, else index 0",
    )
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    setup_logging(args.log_file)
    image = read_image(
        args.input,
        image_type_token=args.image_type_token,
        volume_index=args.volume_index,
        prefer_water=args.prefer_water,
    )
    save_image(image, args.output, dtype=args.dtype)
    print(f"Wrote {args.output}  size={image.GetSize()}  spacing={image.GetSpacing()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
