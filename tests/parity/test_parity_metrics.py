"""对拍：指标 / 焦点损失 / 后处理 vs 官方实现。指标数据优先用阶段1全量基线的 eval_full，没有时退回冒烟运行。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from raid_repro.data.mvtec import list_test, load_mask
from raid_repro.losses import BinaryFocalLoss
from raid_repro.metrics import aupro, image_metrics, image_score_top1p, pixel_metrics, postprocess_map

pytestmark = pytest.mark.parity
ROOT = Path(__file__).resolve().parents[2]


def _eval_dir():
    for run in ("s1_official_full_seed0", "s1_official_smoke_seed0"):
        d = ROOT / "experiments" / "runs" / run / "eval_full"
        if (d / "maps.npy").exists():
            return d
    pytest.skip("缺少 eval_full 产物")


def test_focal_loss_matches_official(official_root):
    from src.loss import BinaryFocalLoss as Off
    g = torch.Generator().manual_seed(0)
    p = torch.rand(4, 1, 16, 16, generator=g).clamp(1e-4, 1 - 1e-4)
    t = (torch.rand(4, 1, 16, 16, generator=g) > 0.7).float()
    assert abs(BinaryFocalLoss()(p, t).item() - Off(alpha=0.5, gamma=4)(p, t).item()) < 1e-6


def test_postprocess_and_top1p_match_official(official_root):
    from src.utils import dists2map
    from src.post_eval import mean_top1p
    m = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    up = F.interpolate(torch.from_numpy(m).reshape(1, 1, 32, 32), size=256, mode="bilinear", align_corners=True)
    ref = dists2map(up.squeeze().numpy(), [256, 256])
    assert np.abs(postprocess_map(m) - ref).max() < 1e-6
    assert abs(image_score_top1p(m.ravel()) - mean_top1p(m.ravel())) < 1e-6


@pytest.mark.slow
def test_seven_metrics_match_official(official_root, data_root):
    from src.post_eval import compute_pro, trapezoid
    from sklearn.metrics import average_precision_score, roc_auc_score
    d = _eval_dir()
    df = pd.read_csv(d / "scores.csv")
    maps_all = np.load(d / "maps.npy", mmap_mode="r")
    idx = np.nonzero((df["class"] == "bottle").values)[0]
    maps = np.asarray(maps_all[idx], dtype=np.float32)
    recs = {str(r.path): r for r in list_test(data_root, "bottle")}
    gts = np.stack([load_mask(recs[p.replace("data/mvtec_ad", str(data_root))].mask_path if p.replace("data/mvtec_ad", str(data_root)) in recs else None) for p in df.loc[idx, "path"]])
    scores, labels = df.loc[idx, "score"].values, df.loc[idx, "label"].values

    im = image_metrics(scores, labels)
    px = pixel_metrics(maps, gts)
    # 官方侧：同一批数组上用官方 sklearn 调用 + post_eval.compute_pro/trapezoid
    f, p = compute_pro(list(maps), list(gts))
    off_pro = trapezoid(f, p, x_max=0.3) / 0.3
    assert abs(px["aupro"] - off_pro) < 1e-3
    assert abs(px["auroc"] - roc_auc_score(gts.ravel(), maps.ravel())) < 1e-4
    assert abs(px["ap"] - average_precision_score(gts.ravel(), maps.ravel())) < 1e-4
    assert abs(im["auroc"] - roc_auc_score(labels, scores)) < 1e-4
    # 与 eval_full 写出的 metrics_full.json 比较（其 maps 在存盘前是 fp32，这里 fp16 存取有舍入，容差放宽到 2e-3）
    js = json.load(open(d / "metrics_full.json"))["per_class"]["bottle"]
    for ours, key, tol in ((im["auroc"], "i_auroc", 1e-4), (im["ap"], "i_ap", 1e-4), (im["f1max"], "i_f1max", 1e-4),
                           (px["auroc"], "p_auroc", 2e-3), (px["ap"], "p_ap", 2e-3), (px["f1max"], "p_f1max", 2e-3),
                           (px["aupro"], "aupro", 2e-3)):
        assert abs(ours - js[key]) < tol, (key, ours, js[key])
