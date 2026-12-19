# ThorSynth preprocessing

The released [ThorSynth](https://thorsynth.github.io/) data, and the organizers' recommended pipeline to turn the native training images into training pairs: crop, rigid alignment, anti-aliasing and resampling, optional deformable registration, masks. Every step may be changed or skipped; state your choices in your method description.

## Released data

### Training: native images

Nothing is registered, resampled, cropped or masked. MRI and CTs are **not aligned** and **not on a common grid**; each image keeps the header (origin, direction, spacing) of its acquisition.

```text
case_001/
  mri.nii.gz       Dixon water MRI, full field of view, intensities as acquired
  mri.json
  ct_br40.nii.gz   photon-counting CT, soft-tissue kernel (Br40), native grid
  ct_br40.json
  ct_bl60.nii.gz   photon-counting CT, lung kernel (Bl60), native grid
  ct_bl60.json
case_002/
  ...
```

- **JSON sidecars:** acquisition metadata of each image, an allowlist of technical DICOM tags (scanner, sequence or reconstruction parameters such as kernel, kVp, CTDIvol, echo and repetition times, slice thickness, pixel spacing). No identifiers, dates or demographics.
- **Zenodo:** four zip files by image type, plus `checksums.sha256`. Each zip keeps the `case_XXX/` folders, so unzipping all of them into one folder gives the layout above.

  | Zip | Contents |
  |-----|----------|
  | `thorsynth_train_mri.zip` | `case_*/mri.nii.gz` and all `case_*/*.json` |
  | `thorsynth_train_ct_br40.zip` | `case_*/ct_br40.nii.gz` |
  | `thorsynth_train_ct_bl60_part1.zip` | `ct_bl60.nii.gz` of `case_001`–`case_054` |
  | `thorsynth_train_ct_bl60_part2.zip` | `ct_bl60.nii.gz` of `case_055`–`case_108` |

  ```bash
  sha256sum -c checksums.sha256
  for z in thorsynth_train_*.zip; do unzip -q "$z" -d thorsynth_train; done
  ```

- Typical grids: MRI ≈ 0.86 × 0.86 × 3 mm; Br40 ≈ 0.65 mm in-plane, Bl60 ≈ 0.35–0.4 mm in-plane, ≈ 0.7 mm slices.

### Validation and test: cropped MRI only

`mri.nii.gz`: the Dixon water MRI, cropped by the organizers with the crop of this pipeline (bounding box of `mri_mask` + 20 mm), on its native grid, with values and pixel type unchanged (no masking, bias-field correction or normalisation). No masks. This MRI defines the geometry of your synthetic CT and the space where evaluation happens.

## Recommended pipeline

The MRI is always the **fixed** image; the CT is the moving image.

| Step | Script (`scripts/pipeline/`) | What it does |
|------|------------------------------|--------------|
| 1. Prepare | `01_prepare.py` | TotalSegmentator body masks on Br40 (`body`) and on the MRI (`body_mr`, run on an N4-corrected copy); CT clipped to [−1024, 3071] and set to −1024 outside the body (removes the CT table). N4 is used only to help registration and segmentation. |
| 2. Anti-alias | `02a_antialias.py` | Gaussian low-pass of each CT in its own native space, so that resampling onto the coarser MRI grid does not alias fine detail and noise (strongest for Bl60). Bl60 is filtered and resampled from its own grid. |
| 3. Register | `02_register.sh` | elastix rigid registration (mutual information, body masks), Br40 → MRI. The same transform is applied to Br40, Bl60 and the CT body mask, resampled onto the native MRI grid (linear for CTs, nearest neighbour for the mask). With `--deformable`, a B-spline registration follows the rigid one. |
| 4. Finalize | `03_finalize.py` | `mri_mask`, crop, `overlap_mask`, CT targets (below). |

### Crop

The crop box is the bounding box of `mri_mask` plus 20 mm, computed **from the MRI only**. It is the code used for the validation and test MRIs, so your training MRIs get the same field of view as the inputs you will receive at inference. Because the box does not depend on the CTs, the pipeline applies it at the end, to the MRI and to the CTs already resampled onto the MRI grid: the result is the same as cropping the MRI first.

### Masks and loss

| Mask | Definition | Available |
|------|------------|-----------|
| `mri_mask` | MRI body (TotalSegmentator `body_trunc` ∪ `body_extremities`) within the MRI field of view (body without its first and last 3 axial slices) | derived from the MRI only; defines the crop of every split |
| `overlap_mask` | `mri_mask` ∩ CT body after alignment to the MRI: body in both images, inside both fields of view, without the CT table | training only, after registration |

**Restrict your loss to `overlap_mask`.** The evaluation only uses voxels where a reference CT exists: Track 1 inside the overlap of the MRI and reference-CT body masks, Track 2 inside the lungs, and only where the two reference registrations agree. Outside `overlap_mask` the training CT has no MRI counterpart, or it was set to −1024 (CT table, body outside the CT field of view): a loss computed there teaches the model a border that does not exist in the MRI.

By default the CT targets are set to −1024 outside `overlap_mask` (recommended); `--no-ct-masking` keeps the CT values there.

The masks are also available as functions in `thorsynth_pp.masks` (`mri_mask`, `overlap_mask`, `ct_target`).

### Outputs per case

```text
<output-root>/<case>/work/
  final/rig/   mri, mri_mask, overlap_mask, ct_br40, ct_bl60   rigid pairs, cropped, on the MRI grid
  final/def/   same after B-spline registration                 only with --deformable
  reg/         elastix transform parameters
```

CTs: `int16` HU in [−1024, 3071]. MRI: original values and pixel type.

## Running it

Requires Python ≥ 3.9, [elastix 5.x](https://github.com/SuperElastix/elastix/releases) (`elastix` and `transformix` on `PATH`) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (a GPU is recommended).

```bash
cd preprocessing
python -m venv .venv && source .venv/bin/activate
pip install -e ".[segmentation,dev]"

# one case
bash scripts/pipeline/run_case.sh --case-id case_001 \
  --mri /data/thorsynth_train/case_001/mri.nii.gz \
  --ct-br40 /data/thorsynth_train/case_001/ct_br40.nii.gz \
  --ct-bl60 /data/thorsynth_train/case_001/ct_bl60.nii.gz \
  --output-root /data/thorsynth_pairs --device gpu

# the whole training set (or --cases case_001 case_002 ...)
python scripts/pipeline/run_batch.py --dataset-root /data/thorsynth_train \
  --output-root /data/thorsynth_pairs --log-file /data/thorsynth_pairs/batch.log
```

Options of `run_case.sh` (also accepted by `run_batch.py`):

| Option | Effect |
|--------|--------|
| `--deformable` | rigid + B-spline registration from the native images (parameters adapted from SynthRAD2025, [`configs/elastix/bspline_synthrad_TH.txt`](configs/elastix/bspline_synthrad_TH.txt)); writes `final/def/` next to `final/rig/`. The CTs are interpolated only once. Set `BSPLINE=<file>` to use your own B-spline parameters. |
| `--no-antialias` | resample the CTs without low-pass filtering |
| `--no-ct-masking` | keep CT values outside `overlap_mask` |
| `--device` | TotalSegmentator device: `gpu`, `gpu:X`, `cpu` |

Details, formulas and parameter files: [`docs/pipeline.md`](docs/pipeline.md).

**Reproducibility.** TotalSegmentator is not bit-for-bit deterministic across runs and hardware: rerunning the pipeline can change the masks by a voxel at their borders, and therefore the crop box and the registration, by less than a millimetre. The validation and test MRIs were cropped once by the organizers and do not change.

## Using your own registration

Any registration may be used to build training pairs (or none); state it in your method description. Whatever you use:

- **Restrict the similarity metric to the body** (e.g. `work/mri_body.nii.gz` and `work/ct_body.nii.gz` from step 1). Outside it the CT is −1024 (CT table removed): that border does not exist in the MRI and would mislead the registration.
- **Use the same transform for both kernels:** Br40 and Bl60 come from the same acquisition.
- **Warp the CT body mask with the same transform** (nearest neighbour) onto the MRI grid, then build `overlap_mask` and the masked CT targets with:

  ```bash
  python scripts/participants/make_overlap_mask.py \
    --mri-mask /data/thorsynth_pairs/case_001/work/final/rig/mri_mask.nii.gz \
    --ct-body my_reg/case_001/ct_body.nii.gz \
    --ct my_reg/case_001/ct_br40.nii.gz my_reg/case_001/ct_bl60.nii.gz \
    --out-dir my_pairs/case_001
  ```

  All inputs must be on the same grid as `mri_mask` (the script checks it).

## Checking a submission

Every synthetic CT must have the geometry of its input MRI (size, spacing, origin, direction):

```bash
python scripts/participants/check_submission_geometry.py --sct sCT.nii.gz --mri mri.nii.gz
```

## Layout

```text
configs/elastix/        rigid and B-spline parameter files
docs/pipeline.md        pipeline details
examples/               CSV template for run_batch.py --csv (placeholder paths)
scripts/pipeline/       recommended pipeline: 01_prepare, 02a_antialias, 02_register.sh, 03_finalize,
                        run_case.sh, run_batch.py
scripts/participants/   make_overlap_mask, check_submission_geometry
scripts/organizers/     convert_dicom, qc_case, package_release (validation/test inputs)
src/thorsynth_pp/       shared helpers (crop, masks, I/O, geometry, intensity, validation)
tests/                  unit tests on synthetic volumes (pytest)
```

## License

GNU GPL v3, see [`LICENSE`](../LICENSE).
