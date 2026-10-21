import json

import numpy as np
import pytest
import torch

from raid_repro.model.moe_filter import GuidedMoEFilter

VARIANTS = {"full": {}, "id4": dict(use_moe_g=False), "id6": dict(use_moe_g=False, use_router_c=False),
            "id2": dict(use_conv_gate=False)}


@pytest.mark.parametrize("name", VARIANTS)
def test_variant_forward_shapes(name):
    m = GuidedMoEFilter(**VARIANTS[name]).eval()
    g = torch.randn(2, 768, 32, 32)
    c = torch.rand(2, 150, 32, 32)
    o = m(g, c, epoch=100)
    assert o.anomaly_map.shape == (2, 1024) and o.min_cost.shape == (2, 1024)


def test_variant_param_ordering():
    n = {k: GuidedMoEFilter(**v).num_parameters() for k, v in VARIANTS.items()}
    assert n["id4"] < n["full"] and n["id2"] == n["full"]  # 去 MoE_g 减参数；去卷积门控只是 gate_scale=0（结构保留）


def test_conv_gate_off_changes_output():
    g, c = torch.randn(1, 768, 32, 32), torch.rand(1, 150, 32, 32)
    torch.manual_seed(0)
    a = GuidedMoEFilter(router_noise=False).eval()
    b = GuidedMoEFilter(router_noise=False, use_conv_gate=False).eval()
    b.load_state_dict(a.state_dict())
    assert (a(g, c, 100).anomaly_map - b(g, c, 100).anomaly_map).abs().max() > 1e-6


@pytest.mark.slow
def test_eval_options(tmp_path, data_root):
    from raid_repro.config import RaidConfig
    from raid_repro.pipeline.build_db import build
    from raid_repro.pipeline.cache_features import run as cache_run
    from raid_repro.pipeline.evaluate import evaluate_run
    from raid_repro.pipeline.train import train
    cache = tmp_path / "cache"
    cache_run(data_root, cache, V=1, seed=0, threads=None, classes=["bottle"], max_images=16, batch=4)
    build(cache, tmp_path / "db", n_templates="all", seed=0, train_cost=True)
    cfg = RaidConfig(batch_size=4, epochs=1, eval_every=1, eval_start=1, dense_warmup_epochs=0, num_workers=0, threads=2)
    train(cfg, cache, tmp_path / "db", tmp_path / "run")
    res = {}
    for name, kw in {"base": {}, "flat": dict(retrieval="flat"), "nomin": dict(add_min_cost=False),
                     "retr_only": dict(retrieval_only=True), "ksem": dict(k_sem=20)}.items():
        _, mean = evaluate_run(tmp_path / "run", "last", cache, tmp_path / "db", save_maps=False, out=tmp_path / name, **kw)
        res[name] = mean
        js = json.load(open(tmp_path / name / "metrics_full.json"))
        assert js["retrieval_median_s"] > 0
    assert res["retr_only"]["i_auroc"] > 0.8  # 仅检索本身就是强基线
    assert res["base"]["i_auroc"] != res["nomin"]["i_auroc"] or res["base"]["p_auroc"] != res["nomin"]["p_auroc"]
