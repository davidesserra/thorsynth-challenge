"""Validation helpers for triplets and submission geometry."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import SimpleITK as sitk

from .geometry import assert_geometries_match, get_geometry, nearly_isotropic
from .io import read_image
from .intensity import hu_range_looks_like_ct, intensity_stats

LOGGER = logging.getLogger(__name__)
PathLike = Union[str, Path]


@dataclass
class ValidationReport:
    """Collect pass/fail checks with human-readable messages."""

    ok: bool = True
    messages: List[str] = field(default_factory=list)

    def add(self, passed: bool, message: str) -> None:
        prefix = "OK" if passed else "FAIL"
        self.messages.append(f"[{prefix}] {message}")
        if not passed:
            self.ok = False

    def raise_if_failed(self) -> None:
        if not self.ok:
            joined = "\n".join(self.messages)
            raise ValueError(f"Validation failed:\n{joined}")

    def as_text(self) -> str:
        status = "PASSED" if self.ok else "FAILED"
        body = "\n".join(self.messages) if self.messages else "(no checks)"
        return f"Validation {status}\n{body}"


def check_submission_geometry(
    sct: sitk.Image,
    mri: sitk.Image,
    *,
    name_sct: str = "sCT",
    name_mri: str = "MRI",
    report: Optional[ValidationReport] = None,
) -> ValidationReport:
    """Check that a synthetic CT matches the input MRI geometry.

    ThorSynth scoring rejects mismatched size/spacing/origin/direction.
    """
    report = report or ValidationReport()
    try:
        assert_geometries_match(sct, mri, name_a=name_sct, name_b=name_mri)
        report.add(True, f"{name_sct} geometry matches {name_mri}")
    except ValueError as exc:
        report.add(False, str(exc))
    return report


def check_ct_hu(
    ct: sitk.Image,
    *,
    name: str = "CT",
    report: Optional[ValidationReport] = None,
) -> ValidationReport:
    """Soft check that intensities look like Hounsfield Units."""
    report = report or ValidationReport()
    stats = intensity_stats(ct)
    looks_ok = hu_range_looks_like_ct(ct)
    report.add(
        looks_ok,
        f"{name} intensity range min={stats['min']}, max={stats['max']} "
        f"(expected roughly CT HU)",
    )
    return report


def check_isotropic(
    image: sitk.Image,
    *,
    spacing_mm: float = 1.0,
    name: str = "image",
    report: Optional[ValidationReport] = None,
) -> ValidationReport:
    report = report or ValidationReport()
    ok = nearly_isotropic(image, target_spacing=spacing_mm)
    g = get_geometry(image)
    report.add(
        ok,
        f"{name} spacing={g['spacing']} (target isotropic {spacing_mm} mm)",
    )
    return report


def validate_triplet(
    mri: sitk.Image,
    ct_br40: sitk.Image,
    ct_bl60: sitk.Image,
    *,
    require_same_ct_grid: bool = False,
    require_mri_match: bool = False,
    require_isotropic_mm: Optional[float] = None,
    log: Optional[logging.Logger] = None,
) -> ValidationReport:
    """Validate a ThorSynth case triplet.

    Parameters
    ----------
    require_same_ct_grid:
        If True, Br40 and Bl60 must share native geometry.
    require_mri_match:
        If True, both CTs must already match the MRI grid (post-registration).
    require_isotropic_mm:
        If set, check that MRI (and CTs when require_mri_match) are isotropic.
    """
    logger = log or LOGGER
    report = ValidationReport()

    for name, img in (("MRI", mri), ("CT_Br40", ct_br40), ("CT_Bl60", ct_bl60)):
        report.add(img.GetDimension() == 3, f"{name} is 3D")

    if require_same_ct_grid:
        try:
            assert_geometries_match(
                ct_br40, ct_bl60, name_a="CT_Br40", name_b="CT_Bl60"
            )
            report.add(True, "Br40 and Bl60 share the same geometry")
        except ValueError as exc:
            report.add(False, str(exc))

    if require_mri_match:
        check_submission_geometry(ct_br40, mri, name_sct="CT_Br40", report=report)
        check_submission_geometry(ct_bl60, mri, name_sct="CT_Bl60", report=report)

    if require_isotropic_mm is not None:
        check_isotropic(mri, spacing_mm=require_isotropic_mm, name="MRI", report=report)
        if require_mri_match:
            check_isotropic(
                ct_br40,
                spacing_mm=require_isotropic_mm,
                name="CT_Br40",
                report=report,
            )
            check_isotropic(
                ct_bl60,
                spacing_mm=require_isotropic_mm,
                name="CT_Bl60",
                report=report,
            )

    check_ct_hu(ct_br40, name="CT_Br40", report=report)
    check_ct_hu(ct_bl60, name="CT_Bl60", report=report)

    logger.info("%s", report.as_text())
    return report


def validate_submission_paths(
    sct_path: PathLike,
    mri_path: PathLike,
    log: Optional[logging.Logger] = None,
) -> ValidationReport:
    """Load sCT and MRI from disk and check submission geometry."""
    logger = log or LOGGER
    sct = read_image(sct_path, log=logger)
    mri = read_image(mri_path, log=logger)
    report = check_submission_geometry(sct, mri)
    check_ct_hu(sct, name="sCT", report=report)
    logger.info("%s", report.as_text())
    return report
