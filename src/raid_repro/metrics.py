"""评测指标与后处理。对应论文 §4.1 / 官方 `src/post_eval.py`（compute_pro、trapezoid、mean_top1p）与 `src/utils.py: dists2map`。"""
from __future__ import annotations

from bisect import bisect

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, label
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def image_score_top1p(map_hw: np.ndarray) -> float:
    """响应值 top 1% 的均值；len×1% 取整为 0 时取最大值（1024 个响应 → 取最大的 10 个）。"""
    v = np.asarray(map_hw).reshape(-1)
    n = int(len(v) * 0.01)
    if n == 0:
        return float(v.max())
    return float(np.sort(v)[::-1][:n].mean())


def postprocess_map(map32: np.ndarray, size: int = 256, sigma: float = 4.0) -> np.ndarray:
    """双线性(align_corners=True)上采样到 size×size → 高斯平滑 σ=sigma。不要用 cv2.resize 做上采样（docs/01 Q18）。"""
    t = torch.as_tensor(np.asarray(map32), dtype=torch.float32).reshape(1, 1, *np.asarray(map32).shape[-2:])
    up = F.interpolate(t, size=size, mode="bilinear", align_corners=True)[0, 0].numpy()
    return gaussian_filter(up, sigma=sigma).astype(np.float32)


def _f1max(labels, scores) -> float:
    p, r, _ = precision_recall_curve(labels, scores)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = 2 * p * r / (p + r)
    return float(np.max(f1[np.isfinite(f1)]))


def image_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    scores, labels = np.asarray(scores), np.asarray(labels)
    return {"auroc": float(roc_auc_score(labels, scores)), "ap": float(average_precision_score(labels, scores)),
            "f1max": _f1max(labels, scores)}


def _trapezoid_upto(x: np.ndarray, y: np.ndarray, x_max: float) -> float:
    """梯形积分到 x_max（x 升序）；x_max 不在 x 中时用两侧线性插值补一段。"""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    corr = 0.0
    if x_max not in x:
        ins = bisect(x.tolist(), x_max)
        assert 0 < ins < len(x)
        y_i = y[ins - 1] + (y[ins] - y[ins - 1]) * (x_max - x[ins - 1]) / (x[ins] - x[ins - 1])
        corr = 0.5 * (y_i + y[ins - 1]) * (x_max - x[ins - 1])
    keep = x <= x_max
    x, y = x[keep], y[keep]
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + corr)


def aupro(maps: np.ndarray, gts: np.ndarray, fpr_limit: float = 0.3) -> float:
    """区域重叠率曲线下面积（FPR ≤ fpr_limit，除以 fpr_limit 归一化）。8 连通域。"""
    maps = np.asarray(maps, dtype=np.float32)
    n = maps.shape[0]
    fp = np.zeros(maps.shape, dtype=np.uint32)
    pro = np.zeros(maps.shape, dtype=np.float64)
    n_ok, n_reg = 0, 0
    for i in range(n):
        lab, k = label(gts[i] > 0, np.ones((3, 3), dtype=int))
        n_reg += k
        ok = lab == 0
        n_ok += int(ok.sum())
        fp[i][ok] = 1
        if k:
            sizes = np.bincount(lab.ravel())[1:]
            w = np.concatenate([[0.0], 1.0 / sizes])
            pro[i] = w[lab]
    order = np.argsort(maps.ravel())[::-1]
    s = maps.ravel()[order]
    fpr = np.cumsum(fp.ravel()[order]).astype(np.float64) / n_ok
    pr = np.cumsum(pro.ravel()[order]) / n_reg
    keep = np.append(np.diff(s) != 0, True)
    fpr, pr = np.clip(fpr[keep], None, 1.0), np.clip(pr[keep], None, 1.0)
    fpr, pr = np.concatenate([[0.0], fpr, [1.0]]), np.concatenate([[0.0], pr, [1.0]])
    return _trapezoid_upto(fpr, pr, fpr_limit) / fpr_limit


def pixel_metrics(maps: np.ndarray, gts: np.ndarray, fpr_limit: float = 0.3) -> dict:
    flat_m, flat_g = np.asarray(maps).reshape(-1), (np.asarray(gts).reshape(-1) > 0).astype(np.uint8)
    return {"auroc": float(roc_auc_score(flat_g, flat_m)), "ap": float(average_precision_score(flat_g, flat_m)),
            "f1max": _f1max(flat_g, flat_m), "aupro": float(aupro(maps, gts, fpr_limit))}


def mean_over_classes(per_class: dict) -> dict:
    keys = next(iter(per_class.values())).keys()
    return {k: float(np.mean([v[k] for v in per_class.values()])) for k in keys}
