import numpy as np

from functions.image_metrics import ImageMetrics, average_scores
from functions.confidence import build_confidence_mask, evaluation_mask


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


def test_confidence_and_average():
    a = np.zeros((16, 16, 8), dtype=np.float32)
    b = a + 20.0
    track = np.ones_like(a, dtype=np.uint8)
    conf = build_confidence_mask(a, b, track, hu_tol=10)
    assert conf.sum() == 0  # all disagree at 20 HU
    conf2 = build_confidence_mask(a, a + 5, track, hu_tol=10)
    assert conf2.sum() == track.size
    ev = evaluation_mask(track, conf2)
    assert ev.sum() == track.size

    s1 = {"mae": 1.0, "ssim": 0.8}
    s2 = {"mae": 3.0, "ssim": 1.0}
    avg = average_scores([s1, s2])
    assert abs(avg["mae"] - 2.0) < 1e-9
    assert abs(avg["ssim"] - 0.9) < 1e-9
