# Ground truth layout (organizer-only)

Never ship this tree to participants. It holds the dual deformable references
and masks used by `evaluate.py`.

```text
track1/   # Br40 / mediastinal
  ct_a/           # DIR A reference CT in MRI space
  ct_b/           # DIR B reference CT in MRI space
  mask/           # MRI∩CT body overlap (track mask)
  confidence/     # optional precomputed agreement mask
  rois_a/         # per-case ROI NIfTIs on reference A
  rois_b/
  rois_indep_ct/  # ROIs segmented on real CT (registration-free path)

track2/   # Bl60 / lung — same layout; mask/ = lung mask
```

ROI names expected by metrics: `lung`, `ascending_aorta`, `thymus`, `bone`,
`adipose`, `skeletal_muscle`.
