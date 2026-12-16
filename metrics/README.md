# ThorSynth metrics

Reference implementation of the [ThorSynth](https://thorsynth.github.io/) /
[Codabench](https://www.codabench.org/competitions/18768/) evaluation metrics
(ISBI 2027).

**Source of truth:** the Codabench competition page. This package mirrors that
text.

## Global metrics

Computed separately for each track inside the evaluation mask
(= track mask ∩ confidence mask, where the two DIR references agree):

| Metric | Role | Direction |
|--------|------|-----------|
| **MAE** | mean absolute HU error | lower better (**ranking**) |
| **ME** | mean signed error `pred − gt` (ranked as **\|ME\|**) | closer to 0 better (**ranking**) |
| **SSIM** | structural similarity | higher better (**ranking**) |
| **PSNR** | peak signal-to-noise | report only |
| **Pearson** | correlation of HU inside the mask | report only |

Track 1 mask: overlap of MRI and reference CT body masks.  
Track 2 mask: lung mask.  
Each metric is evaluated against **DIR A and DIR B** and averaged in `evaluation/`.

## ROI metrics

Regions (organizer-only): lung, ascending aorta, thymus, bone, adipose, skeletal muscle.

For each region, absolute differences of the HU **mean** and of the **10th / 50th / 90th**
percentiles (sCT vs reference). Segmentations on both references are intersected.

**Registration-free variant:** sCT and real CT are segmented independently; only
HU *distributions* are compared (`ROIMetrics.score_independent`).

ROI metrics appear in detailed results; they are **not** in the default ranking
columns (MAE, \|ME\|, SSIM).

## Install

```bash
pip install -r functions/requirements.txt
```

## Usage

```python
from functions.image_metrics import ImageMetrics
from functions.roi_metrics import ROIMetrics
from functions.confidence import build_confidence_mask, evaluation_mask

img = ImageMetrics()
conf = build_confidence_mask(ct_a, ct_b, track_mask, hu_tol=50)
eval_m = evaluation_mask(track_mask, conf)
scores = img.score_patient(ct_a, sct, eval_m)
```

## Relation to other packages

| Path | Role |
|------|------|
| `../preprocessing` | Build aligned training pairs |
| **`metrics/`** | Pure metric functions |
| `../evaluation` | Dual-DIR harness + RankThenMean |

## License

GNU GPL v3.0. Image-similarity helpers adapted from SynthRAD2025/metrics, then
rewritten to match the ThorSynth Codabench specification (SSIM, ME, dual DIR).
