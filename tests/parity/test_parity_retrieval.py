"""对拍：分层检索 vs 官方 faiss IndexIVFFlat(nprobe=5)。优先用阶段1全量基线的 vectordb，没有时退回冒烟运行的（同格式）。"""
from pathlib import Path

import faiss
import numpy as np
import pytest

from raid_repro.data.mvtec import list_test, load_image_rgb
from raid_repro.features.backbone import DinoV2Extractor
from raid_repro.retrieval.vectordb import HierarchicalVectorDB

pytestmark = [pytest.mark.parity, pytest.mark.slow]
ROOT = Path(__file__).resolve().parents[2]


def _vectordb_dir():
    for run in ("s1_official_full_seed0", "s1_official_smoke_seed0"):
        d = ROOT / "experiments" / "runs" / run / "vectordb"
        if (d / "bottle.npz").exists():
            return d
    pytest.skip("缺少官方 vectordb")


def test_retrieval_matches_faiss_ivf(data_root):
    d = _vectordb_dir()
    db = HierarchicalVectorDB.from_official_npz(d, classes=["bottle"], k_sem=5, k_inst=150)
    z = np.load(d / "bottle.npz")
    tokens = np.ascontiguousarray(z["tokens"].astype("float32"))
    quantizer = faiss.IndexFlatL2(384)
    quantizer.add(z["centroids"].astype("float32"))
    index = faiss.IndexIVFFlat(quantizer, 384, 50)
    index.is_trained = True
    index.add(tokens)
    index.nprobe = 5

    ext = DinoV2Extractor()
    recs = [r for r in list_test(data_root, "bottle")][:20]
    n_q, jacc, id_agree, max_diff = 0, [], [], 0.0
    for r in recs:
        feats, _ = ext.extract_images([load_image_rgb(r.path, 0)], batch_size=1)
        q = feats[0].numpy().copy()
        qn = q / np.linalg.norm(q, axis=1, keepdims=True)
        D, I = index.search(np.ascontiguousarray(qn), 150)
        _, cid = quantizer.search(np.ascontiguousarray(qn), 1)
        res = db.retrieve("bottle", q)
        max_diff = max(max_diff, float(np.abs(np.sort(D, 1) / 2 - np.sort(res.cost_volume, 1)).max()))
        for a, b in zip(I, res.inst_ids):
            jacc.append(len(set(a) & set(b)) / len(set(a) | set(b)))
        id_agree.append((cid.flatten() == res.proto_ids).mean())
        n_q += len(q)
    print(f"queries={n_q} max_diff={max_diff:.2e} jaccard={np.mean(jacc):.4f} proto_id_agree={np.mean(id_agree):.4f}")
    assert max_diff < 1e-4
    assert np.mean(jacc) >= 0.98
    assert np.mean(id_agree) >= 0.995
