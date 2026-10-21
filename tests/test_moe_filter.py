import pytest
import torch

from raid_repro.model.moe_filter import GuidedMoEFilter

B = 2


def _inputs(b=B):
    g = torch.Generator().manual_seed(0)
    return torch.randn(b, 768, 32, 32, generator=g), torch.rand(b, 150, 32, 32, generator=g)


def test_forward_shapes():
    m = GuidedMoEFilter().eval()
    x, c = _inputs()
    o = m(x, c, epoch=100)
    assert o.anomaly_map.shape == (B, 1024) and o.min_cost.shape == (B, 1024) and o.loss_bal.ndim == 0
    assert o.route_g.shape == (B, 3) and o.route_c.shape == (B, 3)
    assert (o.anomaly_map >= 0).all() and (o.anomaly_map <= 1).all()
    assert torch.allclose(o.min_cost, c.min(1).values.reshape(B, 1024))


def test_param_count_about_13_85M():
    n = GuidedMoEFilter().num_parameters()
    assert abs(n - 13.85e6) / 13.85e6 < 0.01, n


def test_router_zero_init_uniform_routing():
    m = GuidedMoEFilter(router_noise=False)
    x, c = _inputs()
    o = m(x, c, epoch=100)
    assert torch.allclose(o.route_g, torch.full_like(o.route_g, 1 / 3), atol=1e-6)
    assert torch.allclose(o.route_c, torch.full_like(o.route_c, 1 / 3), atol=1e-6)


def test_topk_mask_has_exactly_two_nonzero():
    from raid_repro.model.moe_filter import _top_k_mask
    sel = torch.softmax(torch.randn(16, 3), 1)
    assert (_top_k_mask(sel, 2).sum(1) == 2).all()


def test_dense_warmup_zero_second_level_loss():
    m = GuidedMoEFilter(router_noise=False, use_moe_g=False)
    x, c = _inputs()
    o = m(x, c, epoch=10)
    assert o.loss_bal.item() == 0.0 and o.route_c is None
    o2 = m(x, c, epoch=30)
    assert o2.loss_bal.item() > 0 and o2.route_c is not None


def test_gradients_flow_to_all_experts():
    m = GuidedMoEFilter().train()
    x, c = _inputs()
    o = m(x, c, epoch=100)
    (o.anomaly_map.mean() + 0.005 * o.loss_bal).backward()
    for name, p in m.named_parameters():
        if "experts_c" in name or "experts_g" in name:
            assert p.grad is not None, name
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.experts_g.parameters())
    assert all(p.grad is not None for p in m.experts_c.parameters())


def test_no_moe_g_variant_shapes():
    m = GuidedMoEFilter(use_moe_g=False, use_router_c=False, use_conv_gate=False).eval()
    x, c = _inputs()
    o = m(x, c, epoch=100)
    assert o.anomaly_map.shape == (B, 1024) and o.route_g.shape == (B, 0) and o.route_c is None
    assert m.num_parameters() < GuidedMoEFilter().num_parameters()


def test_official_state_dict_roundtrip(official_root):
    from src.moe1 import NonlinearMixtureRes
    off = NonlinearMixtureRes(3, 3, 768, 384, 150, 1024, "top1", strategy="top1")
    m = GuidedMoEFilter()
    m.load_official_state_dict(off.state_dict())  # strict=True，键完全对应
    assert m.num_parameters() == sum(p.numel() for p in off.parameters())
