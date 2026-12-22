# ThorSynth metrics

Reference implementation of the ThorSynth evaluation metrics (ISBI 2027).

Use this package to score a synthetic CT against a reference CT on the MRI grid.

Global metrics are computed inside the evaluation mask: body for Track 1, lung for Track 2.

Official validation and test masks are not released. For local experiments on
training data, provide your own mask.

## Geometry

Reference CT, mask and synthetic CT must share the **same MRI grid**.

## Global metrics

| Metric | Role | Direction |
|--------|------|-----------|
| **MAE** | mean absolute HU error | lower better (**ranking**) |
| **ME** | mean signed error `pred − gt` (ranked as **\|ME\|**) | closer to 0 better (**ranking**) |
| **SSIM** | structural similarity | higher better (**ranking**) |
| **PSNR** | peak signal-to-noise | report only |
| **Pearson** | correlation of HU inside the mask | report only |

Track 1 mask: body. Track 2 mask: lung.

## ROI metrics

| Track | Kernel | ROIs |
|-------|--------|------|
| 1 | Br40 | ascending aorta, adipose, skeletal muscle, thymus |
| 2 | Bl60 | lung parenchyma, bone |

For each region: absolute differences of HU **mean** and **10th / 50th / 90th**
percentiles. Ranking uses one score per ROI = mean of those four errors.
You do **not** submit segmentations.

If a ROI mask is missing, that ROI score is NaN.

## Install

```bash
pip install -r metrics/functions/requirements.txt
```

## Usage

```bash
python metrics/score_local.py \
  --ct /path/ct_br40.nii.gz \
  --sct /path/sct.nii.gz \
  --mask /path/masks_case/eval_mask.nii.gz \
  --track 1 \
  --rois-dir /path/masks_case
```

```python
from functions.image_metrics import ImageMetrics
from functions.roi_metrics import ROIMetrics

img = ImageMetrics()
scores = img.score_patient(ct, sct, eval_mask)

roi = ROIMetrics(track="1")
roi_scores = roi.score_patient(ct, sct, roi_masks, eval_mask=eval_mask)
```

## Tests

```bash
cd metrics
PYTHONPATH=. pytest tests
```

## License

GNU GPL v3.0.
