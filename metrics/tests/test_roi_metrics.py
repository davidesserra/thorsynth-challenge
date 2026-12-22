import numpy as np

from functions.roi_metrics import ROIMetrics, ROI_GROUPS_TRACK1, ROI_GROUPS_TRACK2, roi_rank_score


def test_roi_percentiles_and_rank_score():
    gt = np.zeros((8, 8, 4), dtype=np.float32)
    pred = np.ones_like(gt) * 10.0
    mask = np.zeros_like(gt, dtype=np.uint8)
    mask[2:6, 2:6, :] = 1
    out = ROIMetrics(roi_names=("lung",)).score_patient(gt, pred, {"lung": mask})
    assert abs(out["lung_mean_abs_err"] - 10.0) < 1e-6
    assert abs(out["lung_p50_abs_err"] - 10.0) < 1e-6
    assert out["n_voxels_lung"] == 4 * 4 * 4
    assert abs(out["roi_lung"] - 10.0) < 1e-6
    assert abs(roi_rank_score(out, "lung") - 10.0) < 1e-6


def test_empty_roi_is_nan():
    gt = np.zeros((4, 4, 2), dtype=np.float32)
    pred = gt.copy()
    empty = np.zeros_like(gt, dtype=np.uint8)
    out = ROIMetrics(roi_names=("bone",)).score_patient(gt, pred, {"bone": empty})
    assert np.isnan(out["bone_mean_abs_err"])
    assert np.isnan(out["roi_bone"])


def test_track_roi_assignment():
    assert ROIMetrics(track="1").roi_names == ROI_GROUPS_TRACK1
    assert ROIMetrics(track="br40").roi_names == ROI_GROUPS_TRACK1
    assert ROIMetrics(track="2").roi_names == ROI_GROUPS_TRACK2
    assert ROIMetrics(track="bl60").roi_names == ROI_GROUPS_TRACK2
    assert "lung" not in ROI_GROUPS_TRACK1 and "bone" not in ROI_GROUPS_TRACK1
    assert ROI_GROUPS_TRACK2 == ("lung", "bone")
