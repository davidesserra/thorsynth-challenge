"""Command-line entry points."""

from __future__ import annotations

import argparse
import sys

from .logging_utils import setup_logging
from .validate import validate_submission_paths


def check_submission_geometry_main(argv: list[str] | None = None) -> int:
    """CLI: check that an sCT matches an MRI geometry."""
    parser = argparse.ArgumentParser(
        description=(
            "Check that a synthetic CT matches the input MRI geometry "
            "(size, spacing, origin, direction)."
        )
    )
    parser.add_argument("--sct", required=True, help="Path to synthetic CT (.nii.gz)")
    parser.add_argument("--mri", required=True, help="Path to input MRI (.nii.gz)")
    parser.add_argument("--log-file", default=None, help="Optional log file path")
    args = parser.parse_args(argv)

    setup_logging(args.log_file)
    report = validate_submission_paths(args.sct, args.mri)
    print(report.as_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(check_submission_geometry_main())
