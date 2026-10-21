import json

import numpy as np
import pytest

from raid_repro.config import RaidConfig
from raid_repro.pipeline.build_db import build
from raid_repro.pipeline.cache_features import run as cache_run
from raid_repro.pipeline.train import train

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def setup(tmp_path_factory, data_root):
    root = tmp_path_factory.mktemp("train")
    cache = root / "cache"
    cache_run(data_root, cache, V=1, seed=0, threads=None, classes=["bottle", "toothbrush"], max_images=16, batch=4)
    build(cache, root / "db", n_templates="all", seed=0, train_cost=True)
    return cache, root / "db", root


def _cfg(**kw):
    c = RaidConfig(batch_size=4, epochs=2, eval_every=1, eval_start=0, dense_warmup_epochs=1, num_workers=0, threads=2)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_train_runs_and_resumes(setup):
    cache, db, root = setup
    run = root / "run"
    train(_cfg(), cache, db, run)
    rows = open(run / "loss.csv").read().strip().splitlines()
    assert len(rows) == 3  # 表头 + 2 个 epoch
    for line in rows[1:]:
        v = [float(x) for x in line.split(",")]
        assert all(np.isfinite(v))
    for e in (1, 2):
        m = json.load(open(run / f"metrics_epoch{e}.json"))
        assert 0 <= m["mean"]["i_auroc"] <= 1 and set(m["per_class"]) == {"bottle", "toothbrush"}
    assert (run / "checkpoints" / "last.pth").exists() and (run / "checkpoints" / "best.pth").exists()
    assert (run / "config.json").exists()
    # --resume：从 epoch 2 继续训练到 3
    train(_cfg(epochs=3), cache, db, run, resume=True)
    assert len(open(run / "loss.csv").read().strip().splitlines()) == 4
    assert json.load(open(run / "metrics_epoch3.json"))["epoch"] == 3


def test_ablation_flags_train(setup):
    cache, db, root = setup
    run = root / "run_abl"
    train(_cfg(epochs=1, use_moe_g=False, use_router_c=False, use_conv_gate=False), cache, db, run)
    assert (run / "metrics_epoch1.json").exists()


def test_evaluate_full_outputs(setup):
    from raid_repro.pipeline.evaluate import KEYS7, evaluate_run
    cache, db, root = setup
    run = root / "run_eval"
    train(_cfg(epochs=1), cache, db, run)
    per, mean = evaluate_run(run, "last", cache, db, seed=0, save_maps=True)
    out = run / "eval_full_last"
    for f in ("scores.csv", "maps.npy", "metrics_full.json", "results.md"):
        assert (out / f).exists(), f
    js = json.load(open(out / "metrics_full.json"))
    assert set(js["mean"]) == set(KEYS7) and set(js["per_class"]) == {"bottle", "toothbrush"}
    assert all(0.0 <= v <= 1.0 for v in js["mean"].values())
    n = len(open(out / "scores.csv").read().strip().splitlines()) - 1
    m = np.load(out / "maps.npy", mmap_mode="r")
    assert m.shape == (n, 256, 256) and m.dtype == np.float16
    # 与 quick_eval 的 I-AUROC 一致（同一流程、同一随机种子）
    from raid_repro.pipeline.evaluate import load_model_from_ckpt, quick_eval
    from raid_repro.config import RaidConfig
    from raid_repro.retrieval.vectordb import HierarchicalVectorDB
    model, e = load_model_from_ckpt(run / "checkpoints" / "last.pth", RaidConfig.from_json(open(run / "config.json").read()))
    q = quick_eval(cache, HierarchicalVectorDB.load(db), model, e - 1)
    assert abs(q["mean"]["i_auroc"] - mean["i_auroc"]) < 1e-6
