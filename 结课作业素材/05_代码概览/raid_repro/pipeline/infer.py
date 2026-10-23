"""推理管线。对应论文 §3.5 推理 / 官方 `test_eval_mvtec.py: iter_class_inference` 的逐图流程。

流程：原始分辨率测试图 → eval 预处理 → DINOv2 特征 → 按 CLS 预测类别 → 分层检索 → 引导 MoE → prob + min_cost
→ 32×32 响应取 top-1% 均值作为图像得分 → 上采样 + 高斯平滑得到 256×256 异常图。
引导特征 = cat(原始未归一化的 query 特征, 最近语义原型原样向量)；原型范数 0.80-0.97，不是单位范数（见 vectordb.py）。
"""
from __future__ import annotations

import numpy as np
import torch

from raid_repro.data.mvtec import TestRecord, load_image_rgb
from raid_repro.metrics import image_score_top1p, postprocess_map
from raid_repro.retrieval.vectordb import HierarchicalVectorDB, RetrievalResult

GRID = 32


def build_guidance_and_cost(result: RetrievalResult, query_tokens_raw: np.ndarray):
    """→ (guidance [1,768,32,32], cost [1,K,32,32])；行优先 reshape(32,32)，与官方 `feature.reshape(B,H,W,-1)` 一致。"""
    q = torch.as_tensor(query_tokens_raw, dtype=torch.float32)
    g = torch.cat([q, torch.from_numpy(result.proto_guidance)], dim=-1)
    guidance = g.reshape(1, GRID, GRID, -1).permute(0, 3, 1, 2).contiguous()
    cost = torch.from_numpy(result.cost_volume).reshape(1, GRID, GRID, -1).permute(0, 3, 1, 2).contiguous()
    return guidance, cost


@torch.no_grad()
def _filter_one(db, model, patch, cls_tok, epoch):
    pred = db.predict_class(cls_tok.numpy())
    res = db.retrieve(pred, patch.numpy())
    guidance, cost = build_guidance_and_cost(res, patch.numpy())
    out = model(guidance, cost, epoch)
    resp = (out.anomaly_map + out.min_cost)[0].numpy()  # [1024]
    return postprocess_map(resp.reshape(GRID, GRID)), image_score_top1p(resp), pred


def infer_one(extractor, db: HierarchicalVectorDB, model: torch.nn.Module, img_uint8_original: np.ndarray,
              epoch: int = 10 ** 9):
    """→ (map256 [256,256] float32, score float, pred_class str)。输入为原始分辨率图像（eval 预处理路径）。"""
    model.eval()
    patch, cls_tok = extractor.extract_images([img_uint8_original], batch_size=1, path="eval")
    return _filter_one(db, model, patch[0], cls_tok[0], epoch)


def infer_records(extractor, db: HierarchicalVectorDB, model: torch.nn.Module, records: list[TestRecord],
                  batch_size: int = 8, epoch: int = 10 ** 9):
    """批量特征提取 + 逐图检索/滤波。→ (maps [N,256,256] fp16, scores [N], preds list[str])。"""
    model.eval()
    maps, scores, preds = [], [], []
    for i in range(0, len(records), batch_size):
        imgs = [load_image_rgb(r.path, 0) for r in records[i:i + batch_size]]
        patch, cls_tok = extractor.extract_images(imgs, batch_size=batch_size, path="eval")
        for j in range(len(imgs)):
            m, s, p = _filter_one(db, model, patch[j], cls_tok[j], epoch)
            maps.append(m.astype(np.float16))
            scores.append(s)
            preds.append(p)
    return np.stack(maps), np.array(scores), preds
