"""三层向量库与分层检索。对应论文 §3.3 / 官方 `src/detection_mvtec.py`（建库）+ run_train_mvtec.py（检索）。

层次：类原型(CLS 均值，用于预测类别) → 语义原型(L2 归一化 patch token 的 K-means 中心，J=50) → 实例 token(倒排表)。
检索：query 归一化 → 取最近的 k_sem 个语义原型(=faiss nprobe) → 在这些倒排表的并集内按 squared-L2 取最近 k_inst 个。
cost = squared_L2 / 2 = 1 - cos（单位向量），升序排列。

与 docs/01 的出入（已用官方 vectordb 实测）：官方语义原型是"单位向量的均值"，范数 0.80-0.97，**并非单位范数**。
`proto_guidance` 因此原样返回中心向量，不再归一化——这样才能与官方 checkpoint 的输入尺度一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from raid_repro.data.mvtec import CLASSES
from raid_repro.utils import get_logger

log = get_logger("vectordb")


@dataclass
class ClassEntry:
    class_name: str
    class_prototype: np.ndarray  # [384]
    semantic_prototypes: np.ndarray  # [J,384]
    instance_tokens: np.ndarray  # [M,384] 已 L2 归一化 float32
    inverted_lists: list  # 第 j 个: 属于原型 j 的 token 下标 int64
    template_files: list
    _list_id: np.ndarray | None = field(default=None, repr=False)

    @property
    def list_id(self) -> np.ndarray:
        """[M] 每个 token 所属的倒排表编号。"""
        if self._list_id is None:
            lid = np.full(len(self.instance_tokens), -1, dtype=np.int64)
            for j, ids in enumerate(self.inverted_lists):
                lid[ids] = j
            self._list_id = lid
        return self._list_id


@dataclass
class RetrievalResult:
    class_name: str
    cost_volume: np.ndarray  # [HW,K] float32 = 1-cos，升序
    proto_guidance: np.ndarray  # [HW,384] 每个 query 最近的语义原型向量（原样，非单位范数）
    proto_ids: np.ndarray  # [HW]
    inst_ids: np.ndarray  # [HW,K] 指向 instance_tokens 的全局下标


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _sqdist(q: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    d = (q * q).sum(-1, keepdim=True) + (t * t).sum(-1)[None, :] - 2.0 * q @ t.T
    return d.clamp_min_(0)


def _assign(tokens: torch.Tensor, centroids: torch.Tensor, chunk: int = 8192) -> np.ndarray:
    out = [_sqdist(tokens[i:i + chunk], centroids).argmin(1) for i in range(0, len(tokens), chunk)]
    return torch.cat(out).numpy().astype(np.int64)


class HierarchicalVectorDB:
    def __init__(self, n_sem_proto: int = 50, k_sem: int = 5, k_inst: int = 150, seed: int = 0):
        self.n_sem_proto, self.k_sem, self.k_inst, self.seed = n_sem_proto, k_sem, k_inst, seed
        self.entries: dict[str, ClassEntry] = {}
        self._warned = False

    # ------------------------------------------------------------ 建库
    def build_class(self, class_name: str, cls_tokens: np.ndarray, patch_tokens: np.ndarray, template_files: list,
                    centroids: np.ndarray | None = None) -> ClassEntry:
        tokens = _normalize(torch.from_numpy(np.ascontiguousarray(patch_tokens, dtype=np.float32)))
        if centroids is None:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=self.n_sem_proto, n_init=1, max_iter=100, random_state=self.seed)
            centroids = km.fit(tokens.numpy()).cluster_centers_
        centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        lid = _assign(tokens, torch.from_numpy(centroids))
        lists = [np.nonzero(lid == j)[0].astype(np.int64) for j in range(len(centroids))]
        entry = ClassEntry(class_name, np.asarray(cls_tokens, dtype=np.float32).mean(0), centroids, tokens.numpy(),
                           lists, list(template_files))
        self.add(entry)
        return entry

    def add(self, entry: ClassEntry) -> None:
        self.entries[entry.class_name] = entry

    @property
    def classes(self) -> list[str]:
        return list(self.entries)

    def predict_class(self, cls_token: np.ndarray) -> str:
        names = self.classes
        protos = torch.from_numpy(np.stack([self.entries[n].class_prototype for n in names]))
        sim = _normalize(torch.as_tensor(cls_token, dtype=torch.float32)[None]) @ _normalize(protos).T
        return names[int(sim.argmax())]

    # ------------------------------------------------------------ 检索
    def _retrieve(self, class_name, query_tokens, k_sem, k_inst, flat: bool, chunk: int = 256) -> RetrievalResult:
        e = self.entries[class_name]
        k_inst = k_inst or self.k_inst
        q_all = _normalize(torch.as_tensor(query_tokens, dtype=torch.float32))
        tok = torch.from_numpy(e.instance_tokens)
        cen = torch.from_numpy(e.semantic_prototypes)
        lid = torch.from_numpy(e.list_id)
        k_sem = min(k_sem or self.k_sem, len(cen))
        costs, ids, pids = [], [], []
        for i in range(0, len(q_all), chunk):
            q = q_all[i:i + chunk]
            dp = _sqdist(q, cen)
            pids.append(dp.argmin(1))
            d = _sqdist(q, tok)
            if not flat and k_sem < len(cen):
                probe = torch.zeros(len(q), len(cen), dtype=torch.bool)
                probe.scatter_(1, dp.topk(k_sem, largest=False).indices, True)
                d = d.masked_fill(~probe[:, lid], float("inf"))
            k = min(k_inst, d.shape[1])
            v, ix = d.topk(k, dim=1, largest=False)
            if k < k_inst or torch.isinf(v).any():
                if not self._warned:
                    log.warning("候选不足 k_inst=%d，用候选集内最大有限值填充（仅警告一次）", k_inst)
                    self._warned = True
                fin = torch.where(torch.isinf(v), torch.full_like(v, -1.0), v).max(1, keepdim=True).values
                v = torch.where(torch.isinf(v), fin.expand_as(v), v)
                if k < k_inst:
                    v = torch.cat([v, v[:, -1:].expand(-1, k_inst - k)], 1)
                    ix = torch.cat([ix, ix[:, -1:].expand(-1, k_inst - k)], 1)
            costs.append(v / 2.0)
            ids.append(ix)
        proto_ids = torch.cat(pids).numpy().astype(np.int64)
        return RetrievalResult(class_name, torch.cat(costs).numpy().astype(np.float32),
                               e.semantic_prototypes[proto_ids], proto_ids, torch.cat(ids).numpy().astype(np.int64))

    def retrieve(self, class_name, query_tokens, k_sem=None, k_inst=None) -> RetrievalResult:
        return self._retrieve(class_name, query_tokens, k_sem, k_inst, flat=False)

    def retrieve_flat(self, class_name, query_tokens, k_inst=None) -> RetrievalResult:
        return self._retrieve(class_name, query_tokens, None, k_inst, flat=True)

    # ------------------------------------------------------------ 存取
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for n, e in self.entries.items():
            np.savez_compressed(path / f"{n}.npz", class_prototype=e.class_prototype,
                                semantic_prototypes=e.semantic_prototypes, instance_tokens=e.instance_tokens,
                                list_id=e.list_id, template_files=np.array(e.template_files))

    @classmethod
    def load(cls, path: Path, **kw) -> "HierarchicalVectorDB":
        db = cls(**kw)
        for f in sorted(Path(path).glob("*.npz"), key=lambda p: CLASSES.index(p.stem) if p.stem in CLASSES else 99):
            z = np.load(f)
            lid = z["list_id"]
            lists = [np.nonzero(lid == j)[0].astype(np.int64) for j in range(len(z["semantic_prototypes"]))]
            db.add(ClassEntry(f.stem, z["class_prototype"], z["semantic_prototypes"], z["instance_tokens"], lists,
                              [str(s) for s in z["template_files"]]))
        return db

    @classmethod
    def from_official_npz(cls, path: Path, classes=None, **kw) -> "HierarchicalVectorDB":
        """读取阶段1保存的 `vectordb/<class>.npz`（cls_prototype/centroids/tokens(fp16)/list_ids/template_files）。"""
        db = cls(**kw)
        for n in (classes or CLASSES):
            f = Path(path) / f"{n}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            lid = z["list_ids"]
            cen = z["centroids"].astype(np.float32)
            lists = [np.nonzero(lid == j)[0].astype(np.int64) for j in range(len(cen))]
            db.add(ClassEntry(n, z["cls_prototype"].astype(np.float32), cen, np.ascontiguousarray(z["tokens"].astype(np.float32)),
                              lists, [str(s) for s in z["template_files"]]))
        return db
