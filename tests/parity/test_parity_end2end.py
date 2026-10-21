"""端到端对拍：独立推理管线 vs 官方 iter_class_inference（两边 Router 噪声均关闭，官方侧在测试内重算）。
优先用阶段1全量基线（epoch100.pth + vectordb），没有时退回冒烟运行。"""
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from raid_repro.data.mvtec import list_test, load_image_rgb
from raid_repro.features.backbone import DinoV2Extractor
from raid_repro.model.moe_filter import GuidedMoEFilter
from raid_repro.pipeline.infer import infer_one
from raid_repro.retrieval.vectordb import HierarchicalVectorDB

pytestmark = [pytest.mark.parity, pytest.mark.slow]
ROOT = Path(__file__).resolve().parents[2]
N_IMG = 10


def _run():
    for run, ck, classes in (("s1_official_full_seed0", "epoch100.pth", ["bottle", "grid"]),
                             ("s1_official_smoke_seed0", "epoch4.pth", ["bottle", "toothbrush"])):
        d = ROOT / "experiments" / "runs" / run
        if (d / "checkpoints" / ck).exists():
            return d, d / "checkpoints" / ck, classes
    pytest.skip("缺少官方 checkpoint")


def test_end2end_matches_official(official_root, data_root, monkeypatch):
    import json
    import test_eval_mvtec as T
    from src.backbones import get_model
    from src.detection_mvtec import load_vectordb
    from src.moe1 import NonlinearMixtureRes
    from src.utils import get_dataset_info

    run, ckpt, classes = _run()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = json.load(open(run / "config.json"))
    dense = cfg.get("dense_warmup_epochs", 30)
    epoch = int(ck["epoch"]) - 1

    # ---- 官方侧（噪声关闭；只取每类前 N_IMG 张）
    cls, _, _, _, masking, _ = get_dataset_info("MVTec", "masking_only")
    orig_collect = T.collect_test_items
    monkeypatch.setattr(T, "collect_test_items", lambda root, cl: {k: v[:N_IMG] for k, v in orig_collect(root, cl).items()})
    net = NonlinearMixtureRes(3, 3, 768, 384, 150, 1024, "top1", strategy="top1", dense_warmup_epochs=dense, router_noise=False)
    net.load_state_dict(ck["model_state_dict"])
    protos, knn = load_vectordb(str(run / "vectordb"), classes, cls, 50)
    off_model = get_model("dinov2_vits14", "cpu", smaller_edge_size=256)
    args = types.SimpleNamespace(data_root=str(data_root), device="cpu", nlist=50, resolution=256)
    off = {n: rec for n, rec in T.iter_class_inference(args, cls, off_model, net, masking, protos, "L2_normalized", knn, 150, epoch, classes)}

    # ---- 独立实现
    db = HierarchicalVectorDB.from_official_npz(run / "vectordb", classes=classes)
    mine = GuidedMoEFilter(router_noise=False, dense_warmup_epochs=dense)
    mine.load_official_state_dict(ck["model_state_dict"])
    ext = DinoV2Extractor()
    worst_map = worst_score = 0.0
    for c in classes:
        recs = list_test(data_root, c)
        recs = sorted(recs, key=lambda r: str(r.path))[:N_IMG]
        assert [str(r.path) for r in recs] == off[c]["paths"]
        for k, r in enumerate(recs):
            m, s, pred = infer_one(ext, db, mine, load_image_rgb(r.path, 0), epoch=epoch)
            assert pred == c
            worst_map = max(worst_map, float(np.abs(m - off[c]["maps"][k]).max()))
            worst_score = max(worst_score, abs(s - float(off[c]["scores"][k])))
    print(f"{run.name}: max|map diff|={worst_map:.2e} max|score diff|={worst_score:.2e}")
    assert worst_map < 1e-3 and worst_score < 1e-3
