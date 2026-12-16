import numpy as np

from functions.roi_metrics import ROIMetrics, intersect_roi_masks


def test_roi_percentiles():
    gt = np.zeros((8, 8, 4), dtype=np.float32)
    pred = np.ones_like(gt) * 10.0
    mask = np.zeros_like(gt, dtype=np.uint8)
    mask[2:6, 2:6, :] = 1
    out = ROIMetrics(roi_names=("lung",)).score_patient(gt, pred, {"lung": mask})
    assert abs(out["lung_mean_abs_err"] - 10.0) < 1e-6
    assert abs(out["lung_p50_abs_err"] - 10.0) < 1e-6
    assert out["n_voxels_lung"] == 4 * 4 * 4


def test_empty_roi_is_nan():
    gt = np.zeros((4, 4, 2), dtype=np.float32)
    pred = gt.copy()
    empty = np.zeros_like(gt, dtype=np.uint8)
    out = ROIMetrics(roi_names=("bone",)).score_patient(gt, pred, {"bone": empty})
    assert np.isnan(out["bone_mean_abs_err"])


def test_independent_and_intersect():
    gt = np.zeros((10, 10, 4), dtype=np.float32)
    pred = np.ones_like(gt) * 5.0
    gmask = np.zeros_like(gt, dtype=np.uint8)
    pmask = np.zeros_like(gt, dtype=np.uint8)
    gmask[1:5, 1:5, :] = 1
    pmask[2:6, 2:6, :] = 1
    out = ROIMetrics(roi_names=("adipose",)).score_independent(
        gt, pred, {"adipose": gmask}, {"adipose": pmask}
    )
    assert abs(out["indep_adipose_mean_abs_err"] - 5.0) < 1e-6

    a = {"lung": gmask}
    b = {"lung": pmask}
    inter = intersect_roi_masks(a, b)
    assert inter["lung"].sum() == ((gmask > 0) & (pmask > 0)).sum()
