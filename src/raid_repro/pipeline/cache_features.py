"""特征缓存。对应 docs/01 Q10/Q16：把 DINOv2 特征一次性算好，训练时只跑 MoE。

输出（cache/mvtec/）：
  train_feats.npy [R,1024,384] fp16、train_cls.npy [R,384]、train_masks.npy [R,256,256] uint8、train_index.json
      R = N_train×(1+V)；变体 0 = 干净图，1..V = 强制合成异常；全部走 train 路径（256 图 → 448）；
  template_feats.npy / template_cls.npy / template_index.json：全部训练图的 eval 路径特征（模板库来源）；
  test_feats.npy / test_cls.npy / test_index.json：测试图 eval 路径特征；
  cache_meta.json。按类别分块，可断点续做（已完成的类在 .done/ 下有标记）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from raid_repro.data.mvtec import CLASSES, list_test, list_train, load_image_rgb, load_mask
from raid_repro.data.synthetic import SyntheticAnomalyGenerator
from raid_repro.features.backbone import DinoV2Extractor
from raid_repro.utils import get_logger

log = get_logger("cache")
PATCH, DIM = 1024, 384


def _memmap(path: Path, shape, dtype):
    if path.exists():
        m = np.load(path, mmap_mode="r+")
        if m.shape == tuple(shape):
            return m
    return open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))


def run(data_root, out, V=3, seed=0, threads=8, classes=None, max_images=None, batch=8, backbone_source="hub"):
    out = Path(out)
    (out / ".done").mkdir(parents=True, exist_ok=True)
    classes = [c for c in CLASSES if classes is None or c in classes]
    trains = {c: (list_train(data_root, c)[:max_images] if max_images else list_train(data_root, c)) for c in classes}
    def _sub(recs):  # 仅测试用：等间隔抽样，保证正常/异常都有
        return recs[::max(1, len(recs) // max_images)][:max_images] if max_images else recs

    tests = {c: _sub(list_test(data_root, c)) for c in classes}
    n_tr, n_te = sum(len(v) for v in trains.values()), sum(len(v) for v in tests.values())
    R = n_tr * (1 + V)
    tr_f = _memmap(out / "train_feats.npy", (R, PATCH, DIM), np.float16)
    tr_c = _memmap(out / "train_cls.npy", (R, DIM), np.float16)
    tr_m = _memmap(out / "train_masks.npy", (R, 256, 256), np.uint8)
    tp_f = _memmap(out / "template_feats.npy", (n_tr, PATCH, DIM), np.float16)
    tp_c = _memmap(out / "template_cls.npy", (n_tr, DIM), np.float16)
    te_f = _memmap(out / "test_feats.npy", (n_te, PATCH, DIM), np.float16)
    te_c = _memmap(out / "test_cls.npy", (n_te, DIM), np.float16)
    ext = DinoV2Extractor(source=backbone_source, threads=threads)

    tr_idx, tp_idx, te_idx, meta = [], [], [], {"empty_mask_after_resample": 0, "per_class": {}, "seconds": {}}
    r0 = t0 = 0
    te0 = 0
    for c in classes:
        imgs, recs = trains[c], tests[c]
        n = len(imgs)
        done = (out / ".done" / f"{c}.json")
        rows = [r0 + i * (1 + V) + v for i in range(n) for v in range(1 + V)]
        flags = None
        if done.exists():
            flags = json.load(open(done))["is_anomaly"]
            log.info("%s 已完成，跳过", c)
        else:
            tc = time.time()
            flags = []
            # --- train 路径：干净 + V 个合成异常
            for i0 in range(0, n, batch):
                chunk = range(i0, min(i0 + batch, n))
                batch_imgs, batch_masks, batch_flags = [], [], []
                for i in chunk:
                    img256 = load_image_rgb(imgs[i], 256)
                    gen = SyntheticAnomalyGenerator(seed=seed * 1_000_003 + t0 + i)
                    batch_imgs.append(img256); batch_masks.append(np.zeros((256, 256), np.uint8)); batch_flags.append(False)
                    for v in range(V):
                        a, m, fl = gen(img256, c, force_anomaly=True)
                        batch_imgs.append(a); batch_masks.append(m); batch_flags.append(bool(fl))
                p, cl = ext.extract_images(batch_imgs, batch_size=batch, path="train")
                rr = [rows[i0 * (1 + V) + k] for k in range(len(batch_imgs))]
                tr_f[rr] = p.numpy().astype(np.float16)
                tr_c[rr] = cl.numpy().astype(np.float16)
                tr_m[rr] = np.stack(batch_masks)
                flags += batch_flags
            # --- eval 路径：模板库
            for i0 in range(0, n, batch):
                ims = [load_image_rgb(imgs[i], 0) for i in range(i0, min(i0 + batch, n))]
                p, cl = ext.extract_images(ims, batch_size=batch, path="eval")
                tp_f[t0 + i0:t0 + i0 + len(ims)] = p.numpy().astype(np.float16)
                tp_c[t0 + i0:t0 + i0 + len(ims)] = cl.numpy().astype(np.float16)
            # --- 测试集
            for i0 in range(0, len(recs), batch):
                ims = [load_image_rgb(r.path, 0) for r in recs[i0:i0 + batch]]
                p, cl = ext.extract_images(ims, batch_size=batch, path="eval")
                te_f[te0 + i0:te0 + i0 + len(ims)] = p.numpy().astype(np.float16)
                te_c[te0 + i0:te0 + i0 + len(ims)] = cl.numpy().astype(np.float16)
            for a in (tr_f, tr_c, tr_m, tp_f, tp_c, te_f, te_c):
                a.flush()
            json.dump({"is_anomaly": flags, "seconds": time.time() - tc}, open(done, "w"))
            log.info("%s 完成 %.0fs", c, time.time() - tc)
        for i, p in enumerate(imgs):
            for v in range(1 + V):
                tr_idx.append({"row": r0 + i * (1 + V) + v, "image": str(p), "class": c, "variant": v,
                               "is_anomaly": bool(flags[i * (1 + V) + v])})
            tp_idx.append({"row": t0 + i, "image": str(p), "class": c})
        for k, r in enumerate(recs):
            te_idx.append({"row": te0 + k, "image": str(r.path), "class": c, "label": r.label,
                           "mask_path": str(r.mask_path) if r.mask_path else None, "defect": r.defect})
        meta["per_class"][c] = {"train_images": n, "test_images": len(recs)}
        meta["empty_mask_after_resample"] += sum(1 for i in range(n) for v in range(1, 1 + V) if not flags[i * (1 + V) + v])
        r0 += n * (1 + V)
        t0 += n
        te0 += len(recs)
    for name, obj in (("train_index.json", tr_idx), ("template_index.json", tp_idx), ("test_index.json", te_idx)):
        json.dump(obj, open(out / name, "w"), ensure_ascii=False)
    meta.update({"V": V, "seed": seed, "classes": classes, "n_train": n_tr, "n_test": n_te, "rows_train": R,
                 "generated": time.strftime("%F %T")})
    json.dump(meta, open(out / "cache_meta.json", "w"), indent=2, ensure_ascii=False)
    log.info("缓存完成：train rows=%d template=%d test=%d", R, n_tr, n_te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/mvtec_ad")
    ap.add_argument("--out", default="cache/mvtec")
    ap.add_argument("--n_anomaly_variants", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--max_images", type=int, default=None, help="仅测试用：每类最多取多少张")
    a = ap.parse_args()
    run(a.data_root, a.out, a.n_anomaly_variants, a.seed, a.threads,
        a.classes.split(",") if a.classes else None, a.max_images)


if __name__ == "__main__":
    main()
