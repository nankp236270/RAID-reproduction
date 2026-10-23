"""向量库构建。对应论文 §4.1 模板数设置 / 官方 `src/detection_mvtec.py: run_anomaly_detection`。

从缓存的 eval 路径模板特征中抽样（`random.Random(seed).sample`；all_template_classes 用全量；与官方抽到的具体模板不同，docs/01 Q17），
调用 `HierarchicalVectorDB.build_class` 并保存。
可选 `--train_cost`：为全部训练缓存行预先检索代价体（数据库固定，训练期间不再检索）。这是对任务书
“检索放在 DataLoader worker 里”的实现层替换：训练检索总量 ≈ 3629×100 次，预先算一遍（约 1 次/行）比每 epoch 重算省两个数量级的 CPU。
输出 `<out>/<class>.npz`、`<out>/build_meta.json`、(可选) `<out>/train_cost.npy [R,1024,K] fp16`、`<out>/train_proto.npy [R,1024] int16`。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from raid_repro.config import RaidConfig
from raid_repro.data.mvtec import CLASSES
from raid_repro.retrieval.vectordb import HierarchicalVectorDB
from raid_repro.utils import get_logger

log = get_logger("build_db")


def build(cache, out, n_templates="80", seed=0, train_cost=False, classes=None, cfg: RaidConfig | None = None):
    cfg = cfg or RaidConfig()
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tp_idx = json.load(open(cache / "template_index.json"))
    tp_f = np.load(cache / "template_feats.npy", mmap_mode="r")
    tp_c = np.load(cache / "template_cls.npy", mmap_mode="r")
    db = HierarchicalVectorDB(cfg.n_sem_proto, cfg.k_sem, cfg.k_inst, seed)
    rng = random.Random(seed)
    meta = {"n_templates": str(n_templates), "seed": seed, "per_class": {}}
    present = [c for c in CLASSES if any(d["class"] == c for d in tp_idx) and (classes is None or c in classes)]
    for c in present:
        rows = [d["row"] for d in tp_idx if d["class"] == c]
        files = {d["row"]: d["image"] for d in tp_idx if d["class"] == c}
        if str(n_templates) != "all" and c not in cfg.all_template_classes and len(rows) > int(n_templates):
            rows = sorted(rng.sample(rows, int(n_templates)))
        t0 = time.time()
        patches = np.asarray(tp_f[rows], dtype=np.float32).reshape(-1, cfg.feat_dim)
        db.build_class(c, np.asarray(tp_c[rows], dtype=np.float32), patches, [Path(files[r]).name for r in rows])
        meta["per_class"][c] = {"templates": len(rows), "tokens": len(patches), "kmeans_seconds": round(time.time() - t0, 1)}
        log.info("%s: %d 模板, %d tokens, %.1fs", c, len(rows), len(patches), time.time() - t0)
    db.save(out)
    if train_cost:
        tr_idx = json.load(open(cache / "train_index.json"))
        tr_f = np.load(cache / "train_feats.npy", mmap_mode="r")
        R = len(tr_idx)
        cost = open_memmap(out / "train_cost.npy", mode="w+", dtype=np.float16, shape=(R, 1024, cfg.k_inst))
        proto = open_memmap(out / "train_proto.npy", mode="w+", dtype=np.int16, shape=(R, 1024))
        t0 = time.time()
        for n, d in enumerate(tr_idx):
            if d["class"] not in db.entries:
                continue
            r = db.retrieve(d["class"], np.asarray(tr_f[d["row"]], dtype=np.float32))
            cost[d["row"]] = r.cost_volume.astype(np.float16)
            proto[d["row"]] = r.proto_ids.astype(np.int16)
            if n % 500 == 0:
                log.info("train_cost %d/%d  %.0fs", n, R, time.time() - t0)
        cost.flush(); proto.flush()
        meta["train_cost_seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(out / "build_meta.json", "w"), indent=2, ensure_ascii=False)
    return db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/mvtec")
    ap.add_argument("--out", default="cache/mvtec/db_seed0")
    ap.add_argument("--n_templates", default="80", help="整数或 all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_cost", action="store_true")
    ap.add_argument("--classes", default=None)
    a = ap.parse_args()
    build(a.cache, a.out, a.n_templates, a.seed, a.train_cost, a.classes.split(",") if a.classes else None)


if __name__ == "__main__":
    main()
