"""训练。对应论文 §3.5 / 官方 `run_train_mvtec.py: train_anomaly_detection`，但特征与检索代价体来自缓存（docs/01 Q10）。

每个样本：以 p_anomaly 取一个合成异常变体(1..V)，否则取干净变体(0)；类别用真实类别；
引导 = cat(原始查询特征, 最近语义原型原样向量)；代价体来自 build_db --train_cost 预计算（数据库固定）。
损失 = focal(上采样到 256 的 sigmoid 输出, mask) + λ_bal × 两级负载均衡损失。epoch 约定同阶段 1：0 起算传给模型，文件名/日志用已完成数 e。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from raid_repro.config import RaidConfig
from raid_repro.data.mvtec import CLASSES
from raid_repro.losses import BinaryFocalLoss
from raid_repro.model.moe_filter import GuidedMoEFilter
from raid_repro.pipeline.evaluate import quick_eval
from raid_repro.retrieval.vectordb import HierarchicalVectorDB
from raid_repro.utils import get_logger, rss_mb, seed_everything

log = get_logger("train")
GRID = 32


class CachedTrainSet(Dataset):
    def __init__(self, cache, db: HierarchicalVectorDB, cfg: RaidConfig, classes, db_dir):
        self.cache, self.db, self.cfg = Path(cache), db, cfg
        idx = json.load(open(self.cache / "train_index.json"))
        groups: dict[str, list] = {}
        for d in idx:
            if d["class"] in classes and d["class"] in db.entries:
                groups.setdefault(d["image"], []).append(d)
        self.items = [sorted(v, key=lambda d: d["variant"]) for v in groups.values()]
        self.V = max(len(v) for v in self.items) - 1
        self.epoch = 0
        self._feats = self._masks = self._cost = self._proto = None
        self.db_dir = Path(db_dir)
        self.has_cost = (self.db_dir / "train_cost.npy").exists()

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return len(self.items)

    def _open(self):  # memmap 在 worker 内惰性打开
        if self._feats is None:
            self._feats = np.load(self.cache / "train_feats.npy", mmap_mode="r")
            self._masks = np.load(self.cache / "train_masks.npy", mmap_mode="r")
            if self.has_cost:
                self._cost = np.load(self.db_dir / "train_cost.npy", mmap_mode="r")
                self._proto = np.load(self.db_dir / "train_proto.npy", mmap_mode="r")

    def __getitem__(self, i):
        self._open()
        rng = np.random.default_rng([self.cfg.seed, self.epoch, i])
        vs = self.items[i]
        d = vs[int(rng.integers(1, len(vs)))] if (len(vs) > 1 and rng.random() < self.cfg.p_anomaly) else vs[0]
        feat = np.asarray(self._feats[d["row"]], dtype=np.float32)
        if self.has_cost:
            cost = np.asarray(self._cost[d["row"]], dtype=np.float32)
            pid = np.asarray(self._proto[d["row"]]).astype(np.int64)
            proto = self.db.entries[d["class"]].semantic_prototypes[pid]
        else:  # 回退：在线检索（慢）
            r = self.db.retrieve(d["class"], feat)
            cost, proto = r.cost_volume, r.proto_guidance
        mask = np.asarray(self._masks[d["row"]], dtype=np.float32)
        return torch.from_numpy(feat), torch.from_numpy(proto.astype(np.float32)), torch.from_numpy(cost), torch.from_numpy(mask)


def _to_maps(feat, proto, cost):
    B = feat.shape[0]
    g = torch.cat([feat, proto], dim=-1).reshape(B, GRID, GRID, -1).permute(0, 3, 1, 2).contiguous()
    c = cost.reshape(B, GRID, GRID, -1).permute(0, 3, 1, 2).contiguous()
    return g, c


def build_model(cfg: RaidConfig) -> GuidedMoEFilter:
    return GuidedMoEFilter(k=cfg.k_inst, n_experts_g=cfg.n_experts_g, n_experts_c=cfg.n_experts_c, topk_g=cfg.topk_g,
                           dense_warmup_epochs=cfg.dense_warmup_epochs, use_moe_g=cfg.use_moe_g,
                           use_router_c=cfg.use_router_c, use_conv_gate=cfg.use_conv_gate)


def _rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}


def _save(run, model, opt, e, best=False):
    d = Path(run) / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "epoch": e, "rng": _rng_state()}
    if best:
        torch.save(payload, d / "best.pth")
        return
    torch.save(payload, d / f"epoch{e}.pth")
    torch.save(payload, d / "last.pth")
    files = sorted(glob.glob(str(d / "epoch*.pth")), key=lambda f: int(re.findall(r"epoch(\d+)\.pth", f)[0]))
    keep = set(files[-2:]) | {str(d / "epoch50.pth")}
    for f in files:
        if f not in keep:
            os.remove(f)


def train(cfg: RaidConfig, cache, db_dir, run, resume=False, classes=None):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.threads)
    seed_everything(cfg.seed)
    classes = [c for c in CLASSES if classes is None or c in classes]
    db = HierarchicalVectorDB.load(db_dir, n_sem_proto=cfg.n_sem_proto, k_sem=cfg.k_sem, k_inst=cfg.k_inst)
    ds = CachedTrainSet(cache, db, cfg, classes, db_dir)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=False)
    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    crit = BinaryFocalLoss(cfg.focal_alpha, cfg.focal_gamma)
    (run / "config.json").write_text(cfg.to_json())
    start, best = 0, -1.0
    ck = run / "checkpoints" / "last.pth"
    if resume and ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model_state_dict"]); opt.load_state_dict(s["optimizer_state_dict"])
        start = int(s["epoch"])
        torch.set_rng_state(s["rng"]["torch"]); np.random.set_state(s["rng"]["numpy"]); random.setstate(s["rng"]["random"])
        if (run / "best.json").exists():
            best = json.load(open(run / "best.json"))["score"]
        log.info("从 %s 恢复：已完成 %d 个 epoch", ck, start)
    csv_path = run / "loss.csv"
    if start == 0 or not csv_path.exists():
        csv.writer(open(csv_path, "w", newline="")).writerow(["epoch", "focal_loss", "balance_loss", "seconds", "rss_mb"])

    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        ds.set_epoch(epoch)
        model.train()
        sf = sb = 0.0
        n = 0
        for step, (feat, proto, cost, mask) in enumerate(loader):
            g, c = _to_maps(feat, proto, cost)
            opt.zero_grad()
            out = model(g, c, epoch)
            prob = F.interpolate(out.anomaly_map.reshape(-1, 1, GRID, GRID), size=cfg.resolution, mode="bilinear", align_corners=True)
            focal = crit(prob, mask.reshape(-1, 1, cfg.resolution, cfg.resolution))
            loss = focal + cfg.lambda_bal * out.loss_bal
            loss.backward()
            opt.step()
            sf += focal.item(); sb += float(out.loss_bal.detach()); n += 1
            if step % 20 == 0:
                log.info("epoch %d step %d/%d focal %.4f bal %.4f rss %.0fMB", epoch, step, len(loader), focal.item(), float(out.loss_bal.detach()), rss_mb())
        e = epoch + 1
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([e, sf / max(n, 1), sb / max(n, 1), round(time.time() - t0, 2), round(rss_mb(), 1)])
        if e >= cfg.eval_start and (e % cfg.eval_every == 0 or e == cfg.epochs):
            te = time.time()
            res = quick_eval(cache, db, model, epoch, classes)
            res["epoch"], res["eval_seconds"] = e, round(time.time() - te, 1)
            json.dump(res, open(run / f"metrics_epoch{e}.json", "w"), indent=2)
            score = res["mean"]["i_auroc"] + res["mean"]["p_auroc"]
            log.info("eval e=%d I-AUROC %.4f P-AUROC %.4f P-AP %.4f", e, res["mean"]["i_auroc"], res["mean"]["p_auroc"], res["mean"]["p_ap"])
            if score > best:
                best = score
                _save(run, model, opt, e, best=True)
                json.dump({"score": score, "epoch": e}, open(run / "best.json", "w"))
            model.train()
        if e % 10 == 0 or e == cfg.epochs:
            _save(run, model, opt, e)
    log.info("训练完成")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--cache", default="cache/mvtec")
    ap.add_argument("--db", default="cache/mvtec/db_seed0")
    ap.add_argument("--run", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--classes", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=None)
    ap.add_argument("--eval_start", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--ablation", choices=["none", "id4_no_moe_g", "id6_no_moe_g_no_router_c", "id2_no_conv_gate"], default="none")
    ap.add_argument("--no_moe_g", action="store_true")
    ap.add_argument("--no_router_c", action="store_true")
    ap.add_argument("--no_conv_gate", action="store_true")
    a = ap.parse_args()
    cfg = RaidConfig.from_json(open(a.config).read()) if a.config else RaidConfig()
    for k in ("epochs", "eval_every", "eval_start", "batch_size", "threads"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    if a.ablation in ("id4_no_moe_g", "id6_no_moe_g_no_router_c"): cfg.use_moe_g = False
    if a.ablation == "id6_no_moe_g_no_router_c": cfg.use_router_c = False
    if a.ablation == "id2_no_conv_gate": cfg.use_conv_gate = False
    if a.no_moe_g: cfg.use_moe_g = False
    if a.no_router_c: cfg.use_router_c = False
    if a.no_conv_gate: cfg.use_conv_gate = False
    run = Path("experiments/runs") / a.run if "/" not in a.run else Path(a.run)
    train(cfg, a.cache, a.db, run, a.resume, a.classes.split(",") if a.classes else None)


if __name__ == "__main__":
    main()
