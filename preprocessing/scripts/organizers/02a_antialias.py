#!/usr/bin/env python3
"""Anti-aliased CT inputs for transformix (organizer step, after prepare, before register).

The released CTs are resampled from the native photon-counting grid (Br40 ~0.65 mm,
Bl60 ~0.35 mm in-plane, ~0.7 mm slices) onto the native MRI grid (~0.86 x 0.86 x 3 mm).
Downsampling without a low-pass filter folds fine detail and noise into coarse, spurious
grain (aliasing), strongest for the sharp Bl60 kernel. This step smooths each CT in its
native space before transformix applies the (unchanged) registration transform.

Inputs (from 01_prepare.py, in --work):
  ct_br40_clip.nii.gz   Br40 clipped to [-1024, 3071], outside CT body = -1024
  ct_body.nii.gz        CT body mask (Br40 grid)
  mri.nii.gz            original MRI (only its spacing is read)
and --ct-bl60: the NATIVE Bl60 NIfTI (not resampled onto the Br40 grid).

Bl60 is clipped to [-1024, 3071] and set to -1024 outside the CT body (mask resampled
nearest-neighbour onto the Bl60 grid), as prepare does for Br40.

Filter: Gaussian per axis with sigma = sqrt(max(t^2 - s^2, 0)) / 2.355 mm, where t is the
MRI spacing and s the CT spacing along that axis (the filter FWHM brings the native
resolution to the MRI spacing). CT and MRI are both axial and the rigid rotation is a few
degrees, so axes are matched one to one.

Outputs (in --work):
  ct_br40_tx.nii.gz, ct_bl60_tx.nii.gz   float32, used by 02_register.sh for transformix
  antialias.json                         spacings and sigmas used

Registration itself (elastix) still uses ct_br40_clip.nii.gz; only the resampling changes.
--no-antialias writes the same files without smoothing (reproduces the earlier behaviour
for Br40; Bl60 still comes from the native grid).

Example:
  python scripts/organizers/02a_antialias.py --work /path/CASE001/work \\
    --ct-bl60 /path/CASE001/nifti/ct_bl60.nii.gz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

FWHM_TO_SIGMA = 2.355


def antialias_sigmas(ct: sitk.Image, target_spacing) -> np.ndarray:
    """Per-axis Gaussian sigma (mm) to bring the CT resolution to target_spacing."""
    s = np.array(ct.GetSpacing(), float)
    t = np.array(target_spacing, float)
    return np.sqrt(np.maximum(t**2 - s**2, 0.0)) / FWHM_TO_SIGMA


def smooth(img: sitk.Image, sigma: np.ndarray) -> sitk.Image:
    if not (sigma > 0).any():
        return img
    return sitk.SmoothingRecursiveGaussian(img, [float(max(x, 1e-3)) for x in sigma])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True, help="Case work directory (output of 01_prepare.py)")
    p.add_argument("--ct-bl60", default=None, help="Native Bl60 NIfTI (omit if no Bl60)")
    p.add_argument("--no-antialias", action="store_true", help="Write the inputs without smoothing")
    args = p.parse_args(argv)

    work = Path(args.work)
    aa = not args.no_antialias
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(work / "mri.nii.gz"))
    reader.ReadImageInformation()
    mri_spacing = reader.GetSpacing()[:3]
    info = {"antialias": aa, "mri_spacing": list(mri_spacing)}

    t0 = time.time()
    br = sitk.ReadImage(str(work / "ct_br40_clip.nii.gz"), sitk.sitkFloat32)
    sig = antialias_sigmas(br, mri_spacing) if aa else np.zeros(3)
    sitk.WriteImage(smooth(br, sig), str(work / "ct_br40_tx.nii.gz"), useCompression=True)
    info.update(br40_spacing=list(br.GetSpacing()), br40_sigma_mm=sig.round(4).tolist())
    print(f"Br40 spacing={np.round(br.GetSpacing(), 3)} sigma_mm={sig.round(3)} ({time.time() - t0:.0f}s)")

    if args.ct_bl60:
        t0 = time.time()
        body = sitk.ReadImage(str(work / "ct_body.nii.gz"), sitk.sitkUInt8)
        body.CopyInformation(br)
        bl = sitk.ReadImage(args.ct_bl60, sitk.sitkFloat32)
        bl = sitk.Clamp(bl, sitk.sitkFloat32, -1024, 3071)
        body_bl = sitk.Resample(body, bl, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        bl = sitk.Mask(bl, body_bl, outsideValue=-1024)
        sig = antialias_sigmas(bl, mri_spacing) if aa else np.zeros(3)
        sitk.WriteImage(smooth(bl, sig), str(work / "ct_bl60_tx.nii.gz"), useCompression=True)
        info.update(bl60_spacing=list(bl.GetSpacing()), bl60_sigma_mm=sig.round(4).tolist())
        print(f"Bl60 spacing={np.round(bl.GetSpacing(), 3)} sigma_mm={sig.round(3)} ({time.time() - t0:.0f}s)")

    (work / "antialias.json").write_text(json.dumps(info, indent=1))
    print("Anti-alias inputs written:", work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
