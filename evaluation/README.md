# ThorSynth evaluation

Codabench-oriented scoring harness for
[ThorSynth](https://www.codabench.org/competitions/18768/).

Follows the competition text: **two DIR references**, **confidence mask**,
ranking on **MAE / \|ME\| / SSIM**, report-only PSNR & Pearson, ROI mean+percentiles
(+ registration-free ROI variant).

## Role

| Piece | Responsibility |
|-------|----------------|
| `../metrics` | Metric math |
| **`evaluation/`** | Load GT + submission, average A/B, write `metrics.json`, ranking |

## GT layout

```text
ground_truth/track1/          # or track2/
  ct_a/<case>.nii.gz
  ct_b/<case>.nii.gz
  mask/<case>.nii.gz          # Track1 body-overlap / Track2 lung
  confidence/<case>.nii.gz    # optional; else |A-B|<=hu_tol inside mask
  rois_a/<case>/<roi>.nii.gz  # optional
  rois_b/<case>/<roi>.nii.gz
  rois_indep_ct/<case>/<roi>.nii.gz   # optional registration-free CT ROIs
```

Backward compatible: a single `ct/` folder is treated as A=B (no dual-DIR benefit).

## Local run

```bash
pip install -r evaluation/requirements.txt
pip install -r metrics/functions/requirements.txt

python evaluation/evaluate.py \
  --gt-root evaluation/ground_truth/track1 \
  --pred-root evaluation/input \
  --out evaluation/output/metrics.json \
  --track 1
```

## Ranking

```bash
python evaluation/rank_teams.py \
  --input path/to/submissions.json \
  --out ranking.json
```

Default ranking metrics: `mae`, `abs_me`, `ssim`.  
Tie ε defaults to the mean inter-reference disagreement from `evaluate.py`
(`ref_disagreement`), overridable with `--tie-eps-*`.

## Codabench (next)

1. Freeze ROI list + exact tie/bootstrap rules on the website  
2. Ship this repo in the scoring container with organizer GT (incl. ROIs)  
3. Map Codabench folders to `--pred-root` / `--out`

## License

GPL-3.0.
