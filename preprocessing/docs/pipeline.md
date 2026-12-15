# Pipeline details

## Why the MRI is fixed and its grid is kept

At test time a model receives a native MRI, so the training pairs keep that geometry. Resampling (e.g. to 1 mm isotropic) for network training is left to participants.

## N4

N4 bias-field correction is used only to stabilise multimodal registration and MRI body segmentation. The released MRI is the original volume (cropped in finalize).

## Anti-aliasing before resampling

The photon-counting CTs are much finer than the MRI grid (Bl60 ≈0.35 mm in-plane, Br40 ≈0.65 mm, 0.7 mm slices; MRI ≈0.86 × 0.86 × 3 mm). Downsampling without a low-pass filter folds noise and fine detail into spurious coarse grain, especially for Bl60.

Before transformix, `02a_antialias.py` filters each CT in its native space with a Gaussian of, per axis,

σ = √(max(t² − s², 0)) / 2.355 mm  (t = MRI spacing, s = CT spacing),

i.e. a FWHM that brings the CT resolution to the MRI spacing. Mean HU is unchanged. Bl60 is filtered and resampled from its own native grid. Registration is unaffected: elastix uses the unfiltered CT. Pass `--no-antialias` to `run_case.sh` to skip this step.

## Masks

- CT body: TotalSegmentator `-ta body` → `body`
- MRI body: TotalSegmentator `-ta body_mr` → `body_trunc` ∪ `body_extremities`
- MRI field of view: MRI body without a few edge axial slices (`--edge-slices`, default 3)
- MRI mask (`mri_mask.nii.gz`): MRI body ∩ MRI field of view. MRI only, so it is available for validation and test inputs too
- Overlap mask (`overlap_mask.nii.gz`, training only): MRI mask ∩ registered CT body

## Registration

| Stage | Parameter file | Output | Training release |
|-------|----------------|--------|------------------|
| Rigid (Euler) | [`configs/elastix/rigid.txt`](../configs/elastix/rigid.txt) | `work/reg/TransformParameters.0.txt` | yes → `final/rig/` |
| B-spline (optional) | [`configs/elastix/bspline_synthrad_TH.txt`](../configs/elastix/bspline_synthrad_TH.txt) | `work/reg/TransformParameters.1.txt` | no → `final/def/` |

- Fixed = N4 MRI; moving = Br40 with the outside of the body set to −1024; body masks on both.
- transformix applies the same transform to the anti-aliased Br40 and Bl60 (linear interpolation) and to the CT body mask (nearest neighbour).
- `02_register.sh` environment: `RIGID_ONLY=1` (default) or `0` (rigid + B-spline); `FORCE=1` re-runs elastix; `BSPLINE=<file>` overrides the B-spline parameters.

## Finalize

Model inputs depend on the MRI only, so they are prepared identically in every split (as in SynthRAD2025):

- crop box = bounding box of the MRI mask + 20 mm (`--margin-mm`);
- the MRI is cropped and otherwise unchanged (not masked, not N4-corrected).

CT targets are clipped to [−1024, 3071], set to −1024 outside the overlap mask and saved as `int16`.

## Outputs per case

```text
work/final/rig/   mri, mri_mask, ct_br40, ct_bl60, overlap_mask (as released)
work/final/def/   same, after B-spline registration (only with --deformable)
work/reg/         elastix transform parameters
```
