# Elastix parameter files

Used by `scripts/organizers/02_register.sh` (elastix / transformix command line, elastix 5.x).

| File | Role |
| --- | --- |
| `rigid.txt` | Rigid CT→MRI (MRI fixed), used for the training release |
| `bspline_synthrad_TH.txt` | Optional B-spline registration after the rigid one (SynthRAD2025 thorax parameters, changes marked `[ThorSynth]`) |

```bash
# Rigid only (as released)
bash scripts/organizers/02_register.sh <case_work_dir> <ct_bl60.nii.gz>

# Rigid + B-spline
RIGID_ONLY=0 bash scripts/organizers/02_register.sh <case_work_dir> <ct_bl60.nii.gz>
```

Run `scripts/organizers/02a_antialias.py` first: when its outputs (`ct_br40_tx`, `ct_bl60_tx`) are in the work directory, transformix resamples those instead of the unfiltered CTs.
