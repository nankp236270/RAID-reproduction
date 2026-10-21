import json

import numpy as np
import pytest

from raid_repro.pipeline.build_db import build
from raid_repro.pipeline.cache_features import run
from raid_repro.retrieval.vectordb import HierarchicalVectorDB

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def cache(tmp_path_factory, data_root):
    out = tmp_path_factory.mktemp("cache_db")
    run(data_root, out, V=1, seed=0, threads=None, classes=["bottle", "toothbrush"], max_images=12, batch=4)
    return out


def test_template_sampling_and_all_template_class(cache, tmp_path):
    db = build(cache, tmp_path, n_templates="5", seed=0, train_cost=True)
    assert len(db.entries["bottle"].template_files) == 5  # 抽样
    assert len(db.entries["toothbrush"].template_files) == 12  # all_template_classes 用全量
    meta = json.load(open(tmp_path / "build_meta.json"))
    assert meta["per_class"]["bottle"]["templates"] == 5
    db2 = HierarchicalVectorDB.load(tmp_path)
    assert sorted(db2.classes) == ["bottle", "toothbrush"]
    # 相同种子 → 相同模板
    db3 = build(cache, tmp_path / "again", n_templates="5", seed=0)
    assert db3.entries["bottle"].template_files == db.entries["bottle"].template_files
    assert build(cache, tmp_path / "all", n_templates="all", seed=0).entries["bottle"].template_files.__len__() == 12


def test_train_cost_matches_online_retrieval(cache, tmp_path):
    db = build(cache, tmp_path, n_templates="all", seed=0, train_cost=True)
    cost = np.load(tmp_path / "train_cost.npy", mmap_mode="r")
    proto = np.load(tmp_path / "train_proto.npy", mmap_mode="r")
    feats = np.load(cache / "train_feats.npy", mmap_mode="r")
    idx = json.load(open(cache / "train_index.json"))
    assert cost.shape == (len(idx), 1024, 150) and cost.dtype == np.float16
    r = db.retrieve(idx[3]["class"], np.asarray(feats[3], dtype=np.float32))
    assert np.abs(np.asarray(cost[3], dtype=np.float32) - r.cost_volume).max() < 2e-3  # fp16 取整
    assert (np.asarray(proto[3]) == r.proto_ids).all()
