"""评测。对应官方 `test_eval_mvtec.py` / `eval_full_mvtec.py`：用缓存的测试特征跑完整推理并算指标。

- `quick_eval`：I-AUROC、P-AUROC、P-AP（训练中每 eval_every 个 epoch 调用）；
- `main()`：`--run --ckpt best|epoch100 --cache --db --seed [--save_maps]`，输出 `eval_full/{scores.csv, maps.npy, metrics_full.json, results.md}`，
  格式与阶段 1 的 eval_full_mvtec.py 完全一致。
评测时固定 torch 随机种子（Router 推理噪声 0.05）并在结束后恢复 RNG。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from raid_repro.config import RaidConfig
from raid_repro.data.mvtec import CLASSES, load_mask
from raid_repro.metrics import image_metrics, image_score_top1p, pixel_metrics, postprocess_map
from raid_repro.model.moe_filter import GuidedMoEFilter
from raid_repro.pipeline.infer import build_guidance_and_cost
from raid_repro.retrieval.vectordb import HierarchicalVectorDB

GRID = 32
KEYS7 = ["i_auroc", "i_ap", "i_f1max", "p_auroc", "p_ap", "p_f1max", "aupro"]
TITLES = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "AUPRO"]


@torch.no_grad()
def infer_cached(cache, db: HierarchicalVectorDB, model, epoch: int, classes=None, batch: int = 8, seed: int = 0,
                 retrieval: str = "hier", add_min_cost: bool = True, retrieval_only: bool = False, k_sem: int | None = None):
    """按类别流式推理缓存的测试特征。yield (class, rec)；rec: paths, labels, scores, maps(fp32 list), masks(uint8 list), preds, retr_times。

    消融开关（阶段4）：retrieval='hier'|'flat'；add_min_cost=False 时输出只用 sigmoid(M)（docs/01 Q6）；
    retrieval_only=True 时不用模型，异常图 = min_k C（Table 6 ID0）；k_sem 覆盖语义原型探测数。"""
    import time as _t
    cache = Path(cache)
    idx = json.load(open(cache / "test_index.json"))
    feats = np.load(cache / "test_feats.npy", mmap_mode="r")
    clss = np.load(cache / "test_cls.npy", mmap_mode="r")
    classes = [c for c in CLASSES if c in db.entries and (classes is None or c in classes)]
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    was_training = model.training if model is not None else False
    if model is not None:
        model.eval()
    try:
        for c in classes:
            items = [d for d in idx if d["class"] == c]
            rec = dict(paths=[], labels=[], scores=[], maps=[], masks=[], preds=[], retr_times=[])
            for i0 in range(0, len(items), batch):
                chunk = items[i0:i0 + batch]
                gs, cs, pats = [], [], []
                for d in chunk:
                    patch = np.asarray(feats[d["row"]], dtype=np.float32)
                    pred = db.predict_class(np.asarray(clss[d["row"]], dtype=np.float32))
                    tr = _t.perf_counter()
                    res = db.retrieve_flat(pred, patch) if retrieval == "flat" else db.retrieve(pred, patch, k_sem=k_sem)
                    rec["retr_times"].append(_t.perf_counter() - tr)
                    g, co = build_guidance_and_cost(res, patch)
                    gs.append(g); cs.append(co); rec["preds"].append(pred)
                if retrieval_only:
                    resp = torch.cat(cs).amin(dim=1).reshape(len(chunk), -1).numpy()
                else:
                    out = model(torch.cat(gs), torch.cat(cs), epoch)
                    resp = (out.anomaly_map + (out.min_cost if add_min_cost else 0)).numpy()
                for d, r in zip(chunk, resp):
                    rec["paths"].append(d["image"]); rec["labels"].append(d["label"])
                    rec["scores"].append(image_score_top1p(r))
                    rec["maps"].append(postprocess_map(r.reshape(GRID, GRID)))
                    rec["masks"].append(load_mask(Path(d["mask_path"]) if d["mask_path"] else None, 256))
            yield c, rec
    finally:
        torch.set_rng_state(state)
        if model is not None:
            model.train(was_training)


def quick_eval(cache, db, model, epoch, classes=None) -> dict:
    per = {}
    for c, rec in infer_cached(cache, db, model, epoch, classes):
        m = np.stack(rec["masks"]).ravel()
        p = np.stack(rec["maps"]).ravel()
        per[c] = {"i_auroc": float(roc_auc_score(rec["labels"], rec["scores"])), "p_auroc": float(roc_auc_score(m, p)),
                  "p_ap": float(average_precision_score(m, p))}
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in ("i_auroc", "p_auroc", "p_ap")}
    return {"per_class": per, "mean": mean}


def full_class_metrics(rec) -> dict:
    im = image_metrics(np.array(rec["scores"]), np.array(rec["labels"]))
    px = pixel_metrics(np.stack(rec["maps"]), np.stack(rec["masks"]))
    return {"i_auroc": im["auroc"], "i_ap": im["ap"], "i_f1max": im["f1max"], "p_auroc": px["auroc"],
            "p_ap": px["ap"], "p_f1max": px["f1max"], "aupro": px["aupro"]}


def load_model_from_ckpt(ckpt: Path, cfg: RaidConfig, router_noise=True):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GuidedMoEFilter(k=cfg.k_inst, n_experts_g=cfg.n_experts_g, n_experts_c=cfg.n_experts_c, topk_g=cfg.topk_g,
                        dense_warmup_epochs=cfg.dense_warmup_epochs, router_noise=router_noise,
                        use_moe_g=cfg.use_moe_g, use_router_c=cfg.use_router_c, use_conv_gate=cfg.use_conv_gate)
    m.load_state_dict(ck["model_state_dict"])
    return m, int(ck["epoch"])


def evaluate_run(run: Path, ckpt: str, cache, db_dir, seed=0, save_maps=True, classes=None, out=None,
                 retrieval="hier", add_min_cost=True, retrieval_only=False, k_sem=None):
    cfg_path = run / "config.json"
    cfg = RaidConfig.from_json(open(cfg_path).read()) if cfg_path.exists() else RaidConfig()
    if retrieval_only:
        model, e = None, 0
    else:
        model, e = load_model_from_ckpt(run / "checkpoints" / f"{ckpt}.pth", cfg)
    db = HierarchicalVectorDB.load(db_dir, n_sem_proto=cfg.n_sem_proto, k_sem=cfg.k_sem, k_inst=cfg.k_inst)
    out = Path(out) if out else run / ("eval_full" if ckpt == "epoch100" else f"eval_full_{ckpt}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per, all_maps, retr_times = {}, [], []
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "label", "score"])
        for c, rec in infer_cached(cache, db, model, e - 1, classes, seed=seed, retrieval=retrieval,
                                   add_min_cost=add_min_cost, retrieval_only=retrieval_only, k_sem=k_sem):
            retr_times += rec["retr_times"]
            for p, l, s in zip(rec["paths"], rec["labels"], rec["scores"]):
                w.writerow([p, c, l, float(s)])
            if save_maps:
                all_maps.append(np.stack(rec["maps"]).astype(np.float16))
            per[c] = full_class_metrics(rec)
            print(c, {k: round(v * 100, 1) for k, v in per[c].items()}, flush=True)
    if save_maps:
        np.save(out / "maps.npy", np.concatenate(all_maps))
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in KEYS7}
    json.dump({"epoch": e, "per_class": per, "mean": mean, "eval_seconds": round(time.time() - t0, 1),
               "retrieval": retrieval, "add_min_cost": add_min_cost, "retrieval_only": retrieval_only, "k_sem": k_sem,
               "retrieval_median_s": float(np.median(retr_times)) if retr_times else None},
              open(out / "metrics_full.json", "w"), indent=2)
    lines = ["| 类别 | " + " | ".join(TITLES) + " |", "|---|" + "---|" * 7]
    lines += [f"| {c} | " + " | ".join(f"{m[k] * 100:.1f}" for k in KEYS7) + " |" for c, m in per.items()]
    lines.append("| **均值** | " + " | ".join(f"{mean[k] * 100:.1f}" for k in KEYS7) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return per, mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="epoch100", help="best | epoch100 | epochN | last")
    ap.add_argument("--cache", default="cache/mvtec")
    ap.add_argument("--db", default="cache/mvtec/db_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_maps", action="store_true")
    ap.add_argument("--classes", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None, help="输出目录，默认 <run>/eval_full")
    ap.add_argument("--retrieval", choices=["hier", "flat"], default="hier")
    ap.add_argument("--no_add_min_cost", action="store_true", help="输出只用 sigmoid(M)，不加 min_k C（docs/01 Q6）")
    ap.add_argument("--retrieval_only", action="store_true", help="不加载模型，异常图 = min_k C（Table 6 ID0）")
    ap.add_argument("--k_sem", type=int, default=None)
    ap.add_argument("--time_retrieval", action="store_true", help="（兼容）检索耗时中位数总会写入 metrics_full.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    evaluate_run(Path(a.run), a.ckpt, a.cache, a.db, a.seed, a.save_maps, a.classes.split(",") if a.classes else None,
                 a.out, a.retrieval, not a.no_add_min_cost, a.retrieval_only, a.k_sem)


if __name__ == "__main__":
    main()
