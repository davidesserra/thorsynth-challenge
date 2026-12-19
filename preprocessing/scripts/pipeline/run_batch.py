#!/usr/bin/env python3
"""Run run_case.sh on many cases.

Either on the released dataset folder (one folder per case):

  <dataset-root>/case_001/{mri,ct_br40,ct_bl60}.nii.gz
  -> <output-root>/case_001/work/final/rig/ [+ def/]

or on a CSV with columns ID, mri_path, ct_br40_path, ct_bl60_path, output_root
(see examples/example_config.csv).

Any other option is passed on to run_case.sh (e.g. --deformable, --no-antialias,
--no-ct-masking). A failing case is logged and the others go on.

Examples:
  python scripts/pipeline/run_batch.py --dataset-root /data/thorsynth/train \\
    --output-root /data/thorsynth/pairs --deformable
  python scripts/pipeline/run_batch.py --dataset-root /data/thorsynth/train \\
    --output-root /data/thorsynth/pairs --cases case_001 case_026
  python scripts/pipeline/run_batch.py --csv my_cases.csv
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

CSV_COLUMNS = ["ID", "mri_path", "ct_br40_path", "ct_bl60_path", "output_root"]


def cases_from_dataset(root: Path, output_root: Path) -> list[dict]:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "mri.nii.gz").is_file()):
        rows.append({
            "ID": d.name,
            "mri_path": d / "mri.nii.gz",
            "ct_br40_path": d / "ct_br40.nii.gz",
            "ct_bl60_path": d / "ct_bl60.nii.gz",
            "output_root": output_root,
        })
    if not rows:
        raise SystemExit(f"No case folders with mri.nii.gz under {root}")
    return rows


def cases_from_csv(path: str) -> list[dict]:
    rows = list(csv_to_dict(path).values())
    for row in rows:
        required_columns(row, CSV_COLUMNS)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-root", type=Path, help="Folder with one sub-folder per case")
    src.add_argument("--csv", help="CSV config (columns: %s)" % ", ".join(CSV_COLUMNS))
    ap.add_argument("--output-root", type=Path, help="Required with --dataset-root")
    ap.add_argument("--cases", nargs="+", default=None, help="Only these case IDs")
    ap.add_argument("--run-script", default=str(ROOT / "scripts" / "pipeline" / "run_case.sh"))
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--log-file", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Print the commands only")
    args, passthrough = ap.parse_known_args(argv)

    logger = setup_logging(args.log_file)
    if args.dataset_root:
        if args.output_root is None:
            ap.error("--output-root is required with --dataset-root")
        rows = cases_from_dataset(args.dataset_root, args.output_root)
    else:
        rows = cases_from_csv(args.csv)
    if args.cases:
        wanted = set(args.cases)
        rows = [r for r in rows if str(r["ID"]) in wanted]
        missing = wanted - {str(r["ID"]) for r in rows}
        if missing:
            raise SystemExit(f"Cases not found: {sorted(missing)}")

    failures = []
    for i, row in enumerate(rows, 1):
        cmd = ["bash", args.run_script, "--case-id", str(row["ID"]), "--mri", str(row["mri_path"]),
               "--ct-br40", str(row["ct_br40_path"]), "--output-root", str(row["output_root"]),
               "--device", args.device, *passthrough]
        if row.get("ct_bl60_path") and Path(str(row["ct_bl60_path"])).is_file():
            cmd[cmd.index("--output-root"):cmd.index("--output-root")] = ["--ct-bl60", str(row["ct_bl60_path"])]
        else:
            logger.warning("Case %s: no Bl60, Br40 only", row["ID"])
        logger.info("[%d/%d] Case %s: %s", i, len(rows), row["ID"], " ".join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            failures.append(str(row["ID"]))
            logger.error("Case %s failed with code %s", row["ID"], result.returncode)

    if failures:
        logger.error("Failed cases (%d/%d): %s", len(failures), len(rows), failures)
        return 1
    logger.info("Batch finished (%d cases)", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
