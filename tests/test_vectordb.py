import numpy as np
import pytest

from raid_repro.retrieval.vectordb import HierarchicalVectorDB


@pytest.fixture(scope="module")
def db():
    rng = np.random.default_rng(0)
    d = HierarchicalVectorDB(n_sem_proto=10, k_sem=3, k_inst=20, seed=0)
    for name, shift in (("a", 0.0), ("b", 3.0)):
        cls_tok = rng.normal(shift, 1, (6, 384)).astype(np.float32)
        patches = rng.normal(shift, 1, (6 * 100, 384)).astype(np.float32)
        d.build_class(name, cls_tok, patches, [f"{i}.png" for i in range(6)])
    return d


def test_build_class_shapes(db):
    e = db.entries["a"]
    assert e.class_prototype.shape == (384,) and e.semantic_prototypes.shape == (10, 384)
    assert e.instance_tokens.shape == (600, 384) and np.allclose(np.linalg.norm(e.instance_tokens, axis=1), 1, atol=1e-5)
    assert sum(len(x) for x in e.inverted_lists) == 600 and len(e.template_files) == 6
    assert sorted(db.classes) == ["a", "b"]


def test_predict_class_picks_nearest(db):
    rng = np.random.default_rng(1)
    assert db.predict_class(rng.normal(3.0, 1, 384)) == "b"
    assert db.predict_class(rng.normal(0.0, 1, 384)) == "a"


def test_retrieve_cost_in_0_2_and_sorted(db):
    q = np.random.default_rng(2).normal(0, 1, (50, 384)).astype(np.float32)
    r = db.retrieve("a", q)
    assert r.cost_volume.shape == (50, 20) and r.proto_guidance.shape == (50, 384) and r.inst_ids.shape == (50, 20)
    assert r.cost_volume.min() >= 0 and r.cost_volume.max() <= 2.0 + 1e-5
    assert (np.diff(r.cost_volume, axis=1) >= -1e-6).all()


def test_retrieve_subset_of_flat(db):
    q = np.random.default_rng(3).normal(0, 1, (30, 384)).astype(np.float32)
    flat = db.retrieve_flat("a", q)
    r = db.retrieve("a", q)
    assert (r.cost_volume.min(1) >= flat.cost_volume.min(1) - 1e-6).all()  # 分层最近邻不会比暴力更近
    full = db.retrieve("a", q, k_sem=10)  # k_sem = J → 与 flat 完全一致
    assert np.allclose(full.cost_volume, flat.cost_volume, atol=1e-5)
    # 分层结果中的每个实例都来自被探测的倒排表
    e = db.entries["a"]
    probed_ok = [set(e.list_id[row]) for row in r.inst_ids]
    assert all(len(s) <= 3 for s in probed_ok)


def test_proto_guidance_is_nearest_prototype(db):
    e = db.entries["a"]
    q = e.semantic_prototypes[:5] / np.linalg.norm(e.semantic_prototypes[:5], axis=1, keepdims=True)
    r = db.retrieve("a", q)
    assert (r.proto_ids == np.arange(5)).all()
    assert np.allclose(r.proto_guidance, e.semantic_prototypes[:5])  # 原样返回，不归一化


def test_save_load_roundtrip(db, tmp_path):
    db.save(tmp_path)
    db2 = HierarchicalVectorDB.load(tmp_path, n_sem_proto=10, k_sem=3, k_inst=20)
    q = np.random.default_rng(4).normal(0, 1, (10, 384)).astype(np.float32)
    assert np.allclose(db.retrieve("a", q).cost_volume, db2.retrieve("a", q).cost_volume)
    assert sorted(db2.classes) == ["a", "b"] and db2.entries["a"].template_files == db.entries["a"].template_files


def test_injected_centroids(db):
    rng = np.random.default_rng(5)
    d = HierarchicalVectorDB(n_sem_proto=4, k_sem=2, k_inst=5)
    cen = rng.normal(0, 1, (4, 384)).astype(np.float32)
    e = d.build_class("x", rng.normal(0, 1, (2, 384)), rng.normal(0, 1, (200, 384)), ["a", "b"], centroids=cen)
    assert np.allclose(e.semantic_prototypes, cen)
