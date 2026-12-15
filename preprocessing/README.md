# ThorSynth preprocessing

How the [ThorSynth](https://thorsynth.github.io/) training pairs were built, and the code to rebuild them.

## Released training data

Each training case is a folder with four NIfTI files on the **same grid**:

| File | Content |
|------|---------|
| `mri.nii.gz` | Dixon **water** MRI, as acquired (no bias-field correction) |
| `ct_br40.nii.gz` | Soft-tissue kernel CT (Br40), rigidly aligned to the MRI |
| `ct_bl60.nii.gz` | Lung kernel CT (Bl60), same rigid transform as Br40 |
| `body_mask.nii.gz` | Body mask common to MRI and CT (uint8) |

- **Grid:** the native MRI grid, not resampled to 1 mm. You may resample for training; submissions must match the geometry of the input MRI (size, spacing, origin, direction).
- **Outside the mask:** CT = −1024 HU, MRI = 0.
- **CT values:** `int16` HU in [−1024, 3071].
- **Registration:** rigid only. No deformable registration is applied to the training pairs.

## How the pairs were built

The MRI is always the **fixed** image; the CT is the moving image.

1. **Prepare** (`01_prepare.py`) — bias-field correction (N4) of the MRI, used only to help registration; TotalSegmentator body masks on CT and MRI; CT outside the body set to −1024; MRI field-of-view mask.
2. **Anti-alias** (`02a_antialias.py`) — the CTs are much finer than the MRI grid, so each CT is low-pass filtered in its own native space before resampling. Bl60 is resampled from its own native grid.
3. **Register** (`02_register.sh`) — elastix rigid registration (mutual information, body masks); the same transform is applied to Br40, Bl60 and the CT body mask.
4. **Finalize** (`03_finalize.py`) — final mask = MRI body ∩ MRI field of view ∩ registered CT body; crop to the mask.

Details, formulas and parameter files: [`docs/pipeline.md`](docs/pipeline.md).

## Rebuilding pairs

Requirements: Python ≥ 3.9, [elastix 5.x](https://github.com/SuperElastix/elastix/releases) (`elastix` and `transformix` on `PATH`) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).

```bash
cd preprocessing
python -m venv .venv && source .venv/bin/activate
pip install -e ".[segmentation,dicom,dev]"

bash scripts/organizers/run_case.sh \
  --case-id CASE001 \
  --mri /path/to/mri.nii.gz \
  --ct-br40 /path/to/ct_br40.nii.gz \
  --ct-bl60 /path/to/ct_bl60.nii.gz \
  --output-root /path/to/output \
  --device gpu
# → /path/to/output/CASE001/work/final/rig/
```

Many cases: list them in a CSV (see [`examples/example_config.csv`](examples/example_config.csv)) and run `python scripts/organizers/batch_from_csv.py <config.csv>`.

### Optional: deformable registration

If you want deformably registered pairs for your own training, add `--deformable`: a B-spline registration (recommended parameters in [`configs/elastix/bspline_synthrad_TH.txt`](configs/elastix/bspline_synthrad_TH.txt), adapted from SynthRAD2025) runs after the rigid one and writes `final/def/`.

## Layout

```text
configs/elastix/        rigid and B-spline parameter files
docs/pipeline.md        pipeline details
examples/               CSV templates (placeholder paths)
scripts/participants/   submission geometry checker
scripts/organizers/     pipeline: convert_dicom, 01_prepare, 02a_antialias, 02_register, 03_finalize,
                        run_case.sh, batch_from_csv, qc_case, package_release
src/thorsynth_pp/       shared helpers (I/O, geometry, intensity, masks, validation)
tests/                  unit tests on synthetic volumes (pytest)
```

## License

GNU GPL v3, see [`LICENSE`](../LICENSE).
