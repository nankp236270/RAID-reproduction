import json

import numpy as np
import pytest

from raid_repro.pipeline.cache_features import run

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def cache(tmp_path_factory, data_root):
    out = tmp_path_factory.mktemp("cache")
    run(data_root, out, V=1, seed=0, threads=None, classes=["bottle", "toothbrush"], max_images=6, batch=4)
    return out


def test_row_counts_and_alignment(cache):
    idx = json.load(open(cache / "train_index.json"))
    assert len(idx) == 12 * 2  # 2 类 × 6 张 × (1+V)
    feats = np.load(cache / "train_feats.npy", mmap_mode="r")
    assert feats.shape == (24, 1024, 384) and feats.dtype == np.float16
    assert [d["row"] for d in idx] == list(range(24))
    assert json.load(open(cache / "template_index.json"))[0]["class"] == "bottle"
    assert np.load(cache / "template_feats.npy", mmap_mode="r").shape[0] == 12
    assert len(json.load(open(cache / "test_index.json"))) == np.load(cache / "test_feats.npy", mmap_mode="r").shape[0]


def test_mask_nonempty_iff_anomaly(cache):
    idx = json.load(open(cache / "train_index.json"))
    masks = np.load(cache / "train_masks.npy", mmap_mode="r")
    for d in idx:
        assert (masks[d["row"]].sum() > 0) == d["is_anomaly"], d
        if d["variant"] == 0:
            assert not d["is_anomaly"]


def test_features_finite_and_resume_skips(cache, data_root):
    feats = np.load(cache / "train_feats.npy", mmap_mode="r")
    assert np.isfinite(np.asarray(feats[:4], dtype=np.float32)).all()
    before = (cache / ".done" / "bottle.json").stat().st_mtime
    run(data_root, cache, V=1, seed=0, threads=None, classes=["bottle", "toothbrush"], max_images=6, batch=4)
    assert (cache / ".done" / "bottle.json").stat().st_mtime == before  # 已完成的类被跳过
    assert json.load(open(cache / "cache_meta.json"))["rows_train"] == 24
