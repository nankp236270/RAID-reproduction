import numpy as np

from raid_repro.data.mvtec import (CLASSES, FOREGROUND_MODE, TRAIN_COUNTS, list_test, list_train, load_image_rgb,
                                   load_mask, to_tensor_normalized)


def test_classes_count_15():
    assert len(CLASSES) == 15 and set(CLASSES) == set(TRAIN_COUNTS) == set(FOREGROUND_MODE)
    assert sum(TRAIN_COUNTS.values()) == 3629


def test_train_counts_match_dataset(data_root):
    for c in CLASSES:
        assert len(list_train(data_root, c)) == TRAIN_COUNTS[c]


def test_every_defect_image_has_mask(data_root):
    n_anom = n_good = 0
    for c in CLASSES:
        for r in list_test(data_root, c):
            if r.label == 1:
                n_anom += 1
                assert r.mask_path is not None and r.mask_path.exists(), r.path
            else:
                n_good += 1
                assert r.mask_path is None
    assert (n_good, n_anom) == (467, 1258)


def test_load_mask_binary(data_root):
    rec = [r for r in list_test(data_root, "bottle") if r.label == 1][0]
    m = load_mask(rec.mask_path, 256)
    assert m.shape == (256, 256) and m.dtype == np.uint8 and set(np.unique(m)) <= {0, 1} and m.sum() > 0
    assert load_mask(None, 256).sum() == 0


def test_image_loading_and_normalization(data_root):
    p = list_train(data_root, "bottle")[0]
    img = load_image_rgb(p, 256)
    assert img.shape == (256, 256, 3) and img.dtype == np.uint8
    assert load_image_rgb(p, 0).shape[:2] == (900, 900)  # 原分辨率
    t = to_tensor_normalized(img)
    assert t.shape == (3, 256, 256) and t.dtype.is_floating_point
