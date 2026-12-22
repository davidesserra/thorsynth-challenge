import numpy as np

from functions.image_metrics import ImageMetrics


def test_perfect_prediction():
    rng = np.random.default_rng(0)
    gt = rng.normal(0, 100, size=(32, 32, 16)).astype(np.float32)
    mask = np.ones_like(gt, dtype=np.uint8)
    mask[:2] = 0
    scores = ImageMetrics().score_patient(gt, gt.copy(), mask)
    assert scores["mae"] == 0.0
    assert scores["me"] == 0.0
    assert scores["abs_me"] == 0.0
    assert scores["ssim"] > 0.99
    assert scores["pearson"] > 0.99


def test_constant_bias_me():
    gt = np.zeros((24, 24, 12), dtype=np.float32)
    pred = gt + 10.0
    mask = np.ones_like(gt, dtype=np.uint8)
    scores = ImageMetrics().score_patient(gt, pred, mask)
    assert abs(scores["me"] - 10.0) < 1e-5
    assert abs(scores["mae"] - 10.0) < 1e-5
    assert abs(scores["abs_me"] - 10.0) < 1e-5
