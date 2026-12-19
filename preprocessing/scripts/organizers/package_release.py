#!/usr/bin/env python3
"""Organizer helper: package the validation and test inputs.

Validation and test inputs are the Dixon water MRI only, cropped by the pipeline
(scripts/pipeline, 03_finalize: MRI mask bounding box + 20 mm), intensities and
pixel type unchanged, no masks. Training data are released in native form and are
not packaged here.

Does not invent split assignments. Provide a CSV with columns:
  ID,split,source_dir
where split is val|test and source_dir is a pipeline output folder holding the
cropped mri.nii.gz (e.g. <output-root>/<case>/work/final/rig).

Writes <dest-root>/<split>/<ID>/mri.nii.gz.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.csv_config import csv_to_dict, required_columns  # noqa: E402
from thorsynth_pp.logging_utils import setup_logging  # noqa: E402

SPLITS = {"val", "test"}
FILES = ["mri.nii.gz"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split_csv", help="CSV with ID,split,source_dir")
    parser.add_argument("--dest-root", required=True, help="Release root directory")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    logger = setup_logging(args.log_file)
    dest_root = Path(args.dest_root)
    cases = csv_to_dict(args.split_csv)

    for case_id, row in cases.items():
        required_columns(row, ["ID", "split", "source_dir"])
        split = str(row["split"]).lower()
        if split not in SPLITS:
            raise ValueError(f"Invalid split {split!r} for case {case_id}: only val|test "
                             "(training data are released in native form)")
        source = Path(row["source_dir"])
        dest = dest_root / split / str(row["ID"])
        dest.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            src_file = source / name
            if not src_file.is_file():
                raise FileNotFoundError(f"Missing {src_file}")
            shutil.copy2(src_file, dest / name)
            logger.info("Copied %s -> %s", src_file, dest / name)

    logger.info("Validation/test inputs packaged under %s", dest_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
