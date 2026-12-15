#!/usr/bin/env python3
"""Organizer helper: copy preprocessed cases into a release tree.

Does not invent split assignments. Provide a CSV with columns:
  ID,split,source_dir
where split is train|val|test and source_dir points to a preprocess_case output.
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

TRAIN_FILES = [
    "mri.nii.gz",
    "ct_br40.nii.gz",
    "ct_bl60.nii.gz",
    "body_mask.nii.gz",
]
VAL_TEST_FILES = [
    "mri.nii.gz",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_csv", help="CSV with ID,split,source_dir")
    parser.add_argument("--dest-root", required=True, help="Release root directory")
    parser.add_argument(
        "--include-qc",
        action="store_true",
        help="Also copy *_qc.png files when present",
    )
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    logger = setup_logging(args.log_file)
    dest_root = Path(args.dest_root)
    cases = csv_to_dict(args.split_csv)

    for case_id, row in cases.items():
        required_columns(row, ["ID", "split", "source_dir"])
        split = str(row["split"]).lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split {split!r} for case {case_id}")

        source = Path(row["source_dir"])
        dest = dest_root / split / str(row["ID"])
        dest.mkdir(parents=True, exist_ok=True)

        files = TRAIN_FILES if split == "train" else VAL_TEST_FILES
        for name in files:
            src_file = source / name
            if not src_file.is_file():
                if split == "train" and name == "body_mask.nii.gz":
                    logger.warning("Missing optional %s for %s", name, case_id)
                    continue
                raise FileNotFoundError(f"Missing {src_file}")
            shutil.copy2(src_file, dest / name)
            logger.info("Copied %s -> %s", src_file, dest / name)

        if args.include_qc:
            for qc in source.glob("*_qc.png"):
                shutil.copy2(qc, dest / qc.name)

    logger.info("Release packaged under %s", dest_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
