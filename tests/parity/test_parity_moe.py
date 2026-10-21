"""对拍：独立 GuidedMoEFilter vs 官方 NonlinearMixtureRes（两边 router_noise=False）。

1) 随机权重（路由器也随机化，否则零初始化只能测到均匀路由）——始终运行；
2) 阶段1全量基线 epoch100.pth——有产物时运行。
"""
from pathlib import Path

import pytest
import torch

from raid_repro.model.moe_filter import GuidedMoEFilter

pytestmark = pytest.mark.parity
ROOT = Path(__file__).resolve().parents[2]


def _official(sd=None):
    from src.moe1 import NonlinearMixtureRes
    net = NonlinearMixtureRes(3, 3, 768, 384, 150, 1024, "top1", strategy="top1", router_noise=False)
    if sd is not None:
        net.load_state_dict(sd)
    return net


def _randomize(net, seed=0):
    g = torch.Generator().manual_seed(seed)
    for n, p in net.named_parameters():
        if "router" in n:
            p.data = torch.randn(p.shape, generator=g) * (0.05 if "weight" in n else 0.5)
        elif "running" in n:
            pass


def _inputs():
    g = torch.Generator().manual_seed(1)
    return torch.randn(2, 768, 32, 32, generator=g), torch.rand(2, 150, 32, 32, generator=g)


def _compare(off, mine, epoch, train_mode):
    x, c = _inputs()
    off.train(train_mode)
    mine.train(train_mode)
    with torch.no_grad():
        o_out, o_loss, o_match, o_loss2 = off(x, c, epoch)
        m = mine(x, c, epoch)
    assert (o_out - m.anomaly_map).abs().max() < 1e-4, (o_out - m.anomaly_map).abs().max()
    assert (o_match - m.min_cost).abs().max() < 1e-6
    assert abs(float(o_loss) - float(m.loss_bal)) < 1e-5


@pytest.mark.parametrize("epoch", [10, 100])
@pytest.mark.parametrize("train_mode", [False, True])
def test_random_weights_match_official(official_root, epoch, train_mode):
    off = _official()
    _randomize(off)
    mine = GuidedMoEFilter(router_noise=False)
    mine.load_official_state_dict(off.state_dict())
    _compare(off, mine, epoch, train_mode)


@pytest.mark.parametrize("epoch", [10, 100])
def test_trained_checkpoint_matches_official(official_root, baseline_run, epoch):
    sd = torch.load(baseline_run / "checkpoints" / "epoch100.pth", map_location="cpu", weights_only=False)["model_state_dict"]
    off = _official(sd)
    mine = GuidedMoEFilter(router_noise=False)
    mine.load_official_state_dict(sd)
    _compare(off, mine, epoch, False)
