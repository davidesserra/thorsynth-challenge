# Elastix parameter files

Used by `scripts/pipeline/02_register.sh` (elastix / transformix command line, elastix 5.x).

| File | Role |
| --- | --- |
| `rigid.txt` | Rigid CT→MRI (MRI fixed), default of the pipeline |
| `bspline_synthrad_TH.txt` | Optional B-spline registration after the rigid one (SynthRAD2025 thorax parameters, changes marked `[ThorSynth]`) |

```bash
# Rigid only (default)
bash scripts/pipeline/02_register.sh <case_work_dir> <ct_bl60.nii.gz>

# Rigid + B-spline
RIGID_ONLY=0 bash scripts/pipeline/02_register.sh <case_work_dir> <ct_bl60.nii.gz>
```

Run `scripts/pipeline/02a_antialias.py` first: when its outputs (`ct_br40_tx`, `ct_bl60_tx`) are in the work directory, transformix resamples those instead of the unfiltered CTs.
