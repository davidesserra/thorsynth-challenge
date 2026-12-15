# ThorSynth preprocessing

How the [ThorSynth](https://thorsynth.github.io/) training pairs were built, tools to build your own training pairs from them, and the organizers' code to rebuild them.

## Released training data

Each training case is a folder of NIfTI files on the **same grid**:

| File | Content | Validation / test input |
|------|---------|:---:|
| `mri.nii.gz` | Dixon **water** MRI, cropped; intensities as acquired (no masking, bias-field correction or normalisation) | yes |
| `mri_mask.nii.gz` | MRI mask: body within the MRI field of view, derived from the MRI only (uint8) | yes |
| `ct_br40.nii.gz` | Soft-tissue kernel CT (Br40), rigidly aligned to the MRI | — |
| `ct_bl60.nii.gz` | Lung kernel CT (Bl60), same rigid transform as Br40 | — |
| `overlap_mask.nii.gz` | Where both MRI and CT have valid data: `mri_mask` ∩ registered CT body (uint8). Use it to restrict your loss | — |

- **Same preparation in every split:** the MRI, its mask and the crop box are computed from the MRI only (crop = bounding box of `mri_mask` + 20 mm), so validation and test inputs are prepared exactly like the training ones.
- **Grid:** the native MRI grid, not resampled to 1 mm. You may resample for training; submissions must match the geometry of the input MRI (size, spacing, origin, direction).
- **CT values:** `int16` HU in [−1024, 3071]; −1024 outside `overlap_mask` (this also removes the CT table and body parts cut by the CT field of view).
- **Registration:** rigid only. No deformable registration is applied to the training pairs.

## How the pairs were built

The MRI is always the **fixed** image; the CT is the moving image.

1. **Prepare** (`01_prepare.py`) — bias-field correction (N4) of the MRI, used only to help registration; TotalSegmentator body masks on CT and MRI; CT outside the body set to −1024; MRI field-of-view mask.
2. **Anti-alias** (`02a_antialias.py`) — the CTs are much finer than the MRI grid, so each CT is low-pass filtered in its own native space before resampling. Bl60 is resampled from its own native grid.
3. **Register** (`02_register.sh`) — elastix rigid registration (mutual information, body masks); the same transform is applied to Br40, Bl60 and the CT body mask.
4. **Finalize** (`03_finalize.py`) — MRI mask = MRI body ∩ MRI field of view; crop to it (+ 20 mm); overlap mask = MRI mask ∩ registered CT body; CT = −1024 outside the overlap mask.

Details, formulas and parameter files: [`docs/pipeline.md`](docs/pipeline.md).

## Using your own registration

The training pairs are only rigidly aligned: some non-rigid misalignment remains (breathing depth, heart, positioning). **You are free to use any registration** (or none) to build your training pairs, starting from the released files; state the one you used in your method description.

A ready-to-use example deforms a released pair with elastix (B-spline parameters adapted from SynthRAD2025, [`configs/elastix/bspline_synthrad_TH.txt`](configs/elastix/bspline_synthrad_TH.txt)):

```bash
pip install -e preprocessing          # numpy, SimpleITK; elastix 5.x on PATH
python preprocessing/scripts/participants/register_deformable.py \
  --case /path/to/train/case_001 --out /path/to/my_pairs/case_001
# optional: --param my_params.txt [more.txt ...]  (your own elastix parameter files)
```

It registers Br40 to the MRI (N4-corrected for the registration only) inside `overlap_mask`, applies the same deformation to Br40, Bl60 and `overlap_mask`, and writes them on the MRI grid next to the unchanged `mri.nii.gz`.

Things to keep in mind with any method:

- **Restrict the similarity metric to `overlap_mask`.** Outside it the CT was set to −1024 (CT table, body parts outside the CT field of view): that border does not exist in the MRI and would mislead the registration.
- **Warp `overlap_mask` with the same deformation** (nearest neighbour) and intersect it with `mri_mask`, so your loss uses the deformed valid region.
- **Use the same deformation for both kernels:** Br40 and Bl60 come from the same acquisition.
- **The released CTs are already resampled once** onto the MRI grid; deforming them interpolates them again, which slightly smooths fine texture (most visible in Bl60). Native CTs are not distributed at the moment.

## Rebuilding pairs (organizers)

Requires the native (non-released) images, Python ≥ 3.9, [elastix 5.x](https://github.com/SuperElastix/elastix/releases) (`elastix` and `transformix` on `PATH`) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).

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

`--deformable` adds a B-spline registration after the rigid one, computed from the native images, and writes `final/def/`.

## Layout

```text
configs/elastix/        rigid and B-spline parameter files
docs/pipeline.md        pipeline details
examples/               CSV templates (placeholder paths)
scripts/participants/   check_submission_geometry, register_deformable
scripts/organizers/     pipeline: convert_dicom, 01_prepare, 02a_antialias, 02_register, 03_finalize,
                        run_case.sh, batch_from_csv, qc_case, package_release
src/thorsynth_pp/       shared helpers (I/O, geometry, intensity, masks, validation)
tests/                  unit tests on synthetic volumes (pytest)
```

## License

GNU GPL v3, see [`LICENSE`](../LICENSE).
