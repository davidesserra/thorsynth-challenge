"""run_batch (dataset layout, dry run) and package_release (val/test MRI only)."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "train"
    for case, files in {"case_001": ["mri", "ct_br40", "ct_bl60"], "case_002": ["mri", "ct_br40"]}.items():
        (root / case).mkdir(parents=True)
        for f in files:
            (root / case / f"{f}.nii.gz").touch()
            (root / case / f"{f}.json").touch()
    (root / "README.txt").touch()  # not a case folder
    return root


def test_run_batch_dataset_dry_run(dataset: Path, tmp_path: Path):
    batch = _load(SCRIPTS / "pipeline" / "run_batch.py")
    log = tmp_path / "batch.log"
    rc = batch.main(["--dataset-root", str(dataset), "--output-root", str(tmp_path / "out"),
                     "--dry-run", "--log-file", str(log), "--deformable"])
    logging.shutdown()
    assert rc == 0
    cmds = [line for line in log.read_text().splitlines() if "run_case.sh" in line]
    assert len(cmds) == 2
    assert f"--ct-bl60 {dataset / 'case_001' / 'ct_bl60.nii.gz'}" in cmds[0]
    assert "--ct-bl60" not in cmds[1]  # case_002 has no Bl60
    assert all(c.rstrip().endswith("--deformable") for c in cmds)  # passed on to run_case.sh


def test_run_batch_case_filter(dataset: Path, tmp_path: Path):
    batch = _load(SCRIPTS / "pipeline" / "run_batch.py")
    base = ["--dataset-root", str(dataset), "--output-root", str(tmp_path), "--dry-run"]
    assert batch.main(base + ["--cases", "case_002"]) == 0
    with pytest.raises(SystemExit):
        batch.main(base + ["--cases", "case_999"])


def test_package_release_val_test_mri_only(tmp_path: Path):
    pkg = _load(SCRIPTS / "organizers" / "package_release.py")
    src = tmp_path / "work" / "final" / "rig"
    src.mkdir(parents=True)
    for f in ("mri", "mri_mask", "overlap_mask", "ct_br40"):
        (src / f"{f}.nii.gz").write_text(f)
    csv = tmp_path / "split.csv"
    csv.write_text(f"ID,split,source_dir\nV001,val,{src}\nT001,test,{src}\n")
    assert pkg.main([str(csv), "--dest-root", str(tmp_path / "rel")]) == 0
    for split, cid in (("val", "V001"), ("test", "T001")):
        assert sorted(p.name for p in (tmp_path / "rel" / split / cid).iterdir()) == ["mri.nii.gz"]

    csv.write_text(f"ID,split,source_dir\nC001,train,{src}\n")
    with pytest.raises(ValueError):
        pkg.main([str(csv), "--dest-root", str(tmp_path / "rel2")])
