import numpy as np
import torch

from raid_repro.losses import BinaryFocalLoss
from raid_repro.metrics import (aupro, image_metrics, image_score_top1p, mean_over_classes, pixel_metrics,
                                postprocess_map)


def test_focal_matches_official_formula():
    p = torch.tensor([[0.9, 0.2], [0.6, 0.5]]).reshape(1, 1, 2, 2)
    t = torch.tensor([[1.0, 0.0], [1.0, 0.0]]).reshape(1, 1, 2, 2)
    bce = [-np.log(0.9), -np.log(0.8), -np.log(0.6), -np.log(0.5)]
    want = np.mean([0.5 * (1 - np.exp(-b)) ** 4 * b for b in bce])
    assert abs(BinaryFocalLoss()(p, t).item() - want) < 1e-6


def test_top1p_on_1024_takes_10():
    v = np.arange(1024, dtype=np.float32)
    assert abs(image_score_top1p(v) - np.mean(np.arange(1014, 1024))) < 1e-6
    assert image_score_top1p(np.array([1.0, 5.0, 3.0])) == 5.0  # 长度×1% = 0 → 取最大值


def test_image_metrics_perfect_separation():
    m = image_metrics(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]))
    assert m == {"auroc": 1.0, "ap": 1.0, "f1max": 1.0}


def _gt(n=4, size=64):
    g = np.zeros((n, size, size), np.uint8)
    g[0, 10:20, 10:20] = 1
    g[1, 30:50, 5:15] = 1
    g[1, 5:10, 40:60] = 1
    g[2, 20:40, 20:40] = 1
    return g


def test_aupro_perfect_prediction_is_1():
    g = _gt()
    assert abs(aupro(g.astype(np.float32), g) - 1.0) < 1e-6
    m = pixel_metrics(g.astype(np.float32), g)
    assert m["auroc"] == 1.0 and m["aupro"] > 0.999 and m["f1max"] == 1.0


def test_aupro_random_below_0_6():
    g = _gt()
    rnd = np.random.default_rng(0).random(g.shape).astype(np.float32)
    assert aupro(rnd, g) < 0.6


def test_aupro_small_region_counts_as_much_as_large():
    # 两个区域：大区域被完全检出、小区域完全漏检 → PRO 约 0.5 的上限；
    g = np.zeros((1, 64, 64), np.uint8)
    g[0, 0:30, 0:30] = 1
    g[0, 40:42, 40:42] = 1
    m = np.zeros((1, 64, 64), np.float32)
    m[0, 0:30, 0:30] = 1.0
    m[0, 40:42, 40:42] = -1.0
    assert 0.4 < aupro(m, g, fpr_limit=1.0) < 0.6


def test_postprocess_map_shape_and_smoothing():
    m = np.zeros((32, 32), np.float32)
    m[16, 16] = 1.0
    out = postprocess_map(m)
    assert out.shape == (256, 256) and out.dtype == np.float32 and 0 < out.max() < 1.0


def test_mean_over_classes():
    assert mean_over_classes({"a": {"x": 1.0}, "b": {"x": 3.0}}) == {"x": 2.0}
