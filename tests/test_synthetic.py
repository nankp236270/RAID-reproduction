import numpy as np
import pytest

from raid_repro.data import synthetic as S

RNG_IMG = np.random.default_rng(0)


def _img(n=256):
    return (RNG_IMG.random((n, n, 3)) * 255).astype(np.uint8)


def test_perlin_shape_and_range():
    rng = np.random.default_rng(0)
    for res in [(1, 1), (4, 8), (32, 32)]:
        p = S.rand_perlin_2d((256, 256), res, rng)
        assert p.shape == (256, 256) and p.dtype == np.float32
        assert np.abs(p).max() < 1.5 and p.std() > 0.01


def test_foreground_mode3_all_ones():
    m = S.foreground_mask(_img(), 3)
    assert m.shape == (256, 256) and m.min() == 1 and m.max() == 1


def test_foreground_modes_complementary():
    img = np.zeros((256, 256, 3), np.uint8)
    img[:, 128:] = 255
    m1, m2 = S.foreground_mask(img, 1), S.foreground_mask(img, 2)
    assert (m1 + m2 == 1).all()  # mode1 与 mode2 互补


def test_generator_returns_clean_half_of_time():
    g = S.SyntheticAnomalyGenerator(seed=1)
    img = _img()
    # 任务书写 1000 次 ±0.03，但该容差只有约 1.9σ（会随机失败）；保持容差 0.03，样本量加到 3000（约 3.3σ）
    flags = [g(img, "carpet")[2] for _ in range(3000)]
    assert abs(np.mean(flags) - 0.5) < 0.03
    # 干净分支返回原图与全零 mask
    g2 = S.SyntheticAnomalyGenerator(seed=2, p_anomaly=0.0)
    out, mask, flag = g2(img, "carpet")
    assert (out == img).all() and mask.sum() == 0 and flag is False


def test_mask_inside_foreground():
    g = S.SyntheticAnomalyGenerator(seed=3)
    img = _img()
    for cls in ("bottle", "hazelnut", "carpet"):
        fg = S.foreground_mask(img, S.FOREGROUND_MODE[cls])
        for _ in range(20):
            _, m, flag = g(img, cls, force_anomaly=True)
            if flag:
                assert (m <= fg).all()


def test_anomaly_mask_nonempty_when_flagged():
    g = S.SyntheticAnomalyGenerator(seed=4)
    img = _img()
    n = 0
    for _ in range(50):
        out, m, flag = g(img, "carpet", force_anomaly=True)
        if flag:
            n += 1
            assert m.sum() > 0 and out.shape == img.shape and out.dtype == np.uint8 and set(np.unique(m)) <= {0, 1}
        else:
            assert m.sum() == 0
    assert n >= 40


@pytest.mark.parametrize("fn", S.AUGMENTERS)
def test_each_augmenter_preserves_shape_dtype(fn):
    rng = np.random.default_rng(0)
    img = _img()
    for _ in range(10):
        out = fn(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_invert_default_is_identity_like_official():
    img = _img()
    assert (S.invert(img, np.random.default_rng(0)) == img).all()


def test_rotate_noise_keeps_float32_2d():
    n = S.rotate_noise(np.random.rand(256, 256).astype(np.float32), np.random.default_rng(0))
    assert n.shape == (256, 256) and n.dtype == np.float32


def test_seed_reproducible():
    img = _img()
    a = S.SyntheticAnomalyGenerator(seed=7)(img, "carpet", force_anomaly=True)
    b = S.SyntheticAnomalyGenerator(seed=7)(img, "carpet", force_anomaly=True)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
