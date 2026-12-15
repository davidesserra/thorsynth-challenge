#!/usr/bin/env python3
"""Run scripts/organizers/run_case.sh for every row in a CSV config.

CSV columns (required):
  ID, mri_path, ct_br40_path, ct_bl60_path, output_root

output_root is the parent directory under which <ID>/work will be created.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from thorsynth_pp.csv_config import csv_to_dict, required_columns  # noqa: E402
from thorsynth_pp.logging_utils import setup_logging  # noqa: E402

REQUIRED = ["ID", "mri_path", "ct_br40_path", "ct_bl60_path", "output_root"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_csv")
    parser.add_argument(
        "--run-script",
        default=str(ROOT / "scripts" / "organizers" / "run_case.sh"),
    )
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    logger = setup_logging(args.log_file)
    cases = csv_to_dict(args.config_csv)
    failures = []

    for case_id, row in cases.items():
        required_columns(row, REQUIRED)
        cmd = [
            "bash",
            args.run_script,
            "--case-id",
            str(row["ID"]),
            "--mri",
            str(row["mri_path"]),
            "--ct-br40",
            str(row["ct_br40_path"]),
            "--ct-bl60",
            str(row["ct_bl60_path"]),
            "--output-root",
            str(row["output_root"]),
            "--device",
            args.device,
        ]
        logger.info("Case %s: %s", case_id, " ".join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            failures.append(case_id)
            logger.error("Case %s failed with code %s", case_id, result.returncode)

    if failures:
        logger.error("Failed cases: %s", failures)
        return 1
    logger.info("Batch finished (%d cases)", len(cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
