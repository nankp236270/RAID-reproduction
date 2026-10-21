"""引导式 MoE 滤波器。对应论文 §3.4 / 官方 `src/moe1.py: NonlinearMixtureRes`、`src/expert.py: Expert_layer1/2`、`Router`。

两级结构（B=batch，HW=1024，网格 32×32）：
1. 第一级 MoE_g：卷积路由器 → softmax → top-k 硬 mask（直通梯度）→ 专家（Conv3×3+BN+ReLU，拼接残差）→ 以**全 softmax 概率**加权求和
   （docs/01 Q7：官方不是 top-2 归一化权重，top-2 只体现在专家输入的 mask 上）。
2. 第二级去噪专家（Cross-attention + 卷积门控）：前 `dense_warmup_epochs` 个 epoch 三个专家取平均（docs/01 Q5），之后由路由器稠密加权。

官方 state_dict 键映射（`load_official_state_dict`，strict=True）：
    router.conv1.*      → router_g.conv.*
    router2.conv1.*     → router_c.conv.*
    models.{i}.conv.*   → experts_g.{i}.conv.*
    models2.{i}.*       → experts_c.{i}.*
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvRouter(nn.Module):
    """Conv(patch, stride) → 空间均值 → 加噪声。零初始化（初始 logits=噪声，近似均匀路由）。"""

    def __init__(self, in_ch: int, n_experts: int, patch: int = 4, stride: int = 4, noise_train: float = 0.01,
                 noise_eval: float = 0.05, add_noise: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, n_experts, patch, stride)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.n_experts, self.noise_train, self.noise_eval, self.add_noise = n_experts, noise_train, noise_eval, add_noise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.conv(x).mean(dim=(2, 3))  # [B,E]
        if not self.add_noise:
            return logits
        if self.training:
            return logits + self.noise_train * torch.rand(logits.shape[0], self.n_experts, device=x.device)
        return logits + self.noise_eval * torch.rand_like(logits)


class GuidanceExpert(nn.Module):
    """Conv3×3+BN+ReLU，输出 cat([x, conv(x)])。"""

    def __init__(self, in_ch: int = 768, out_ch: int = 384):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.conv(x)], dim=1)


class DenoiseExpert(nn.Module):
    """复刻官方 `Expert_layer2`（head='conv3x3'）：引导特征 x1 做 query，代价体 x2 做 key/value 的全局交叉注意力，
    value 乘以卷积门控 (1 + gate_scale·σ(gate(x2)))，残差 + LN 后接 3×3 卷积头，输出 (sigmoid 概率, 代价体通道最小值)。"""

    def __init__(self, guid_ch: int = 1152, k: int = 150, num_groups: int = 5, gate_scale: float = 0.1,
                 head_gn_groups: int = 5):
        super().__init__()
        assert k % num_groups == 0 and k % head_gn_groups == 0
        self.K, self.gate_scale = k, gate_scale
        self.proj_x1 = nn.Sequential(nn.Conv2d(guid_ch, k, 3, padding=1, bias=False), nn.GroupNorm(num_groups, k), nn.SiLU())
        self.proj_x2_id = nn.Sequential(nn.Conv2d(k, k, 1, bias=False), nn.GroupNorm(num_groups, k))
        self.q = nn.Linear(k, k, bias=False)
        self.k = nn.Linear(k, k, bias=False)
        self.v = nn.Linear(k, k, bias=False)
        self.gate = nn.Sequential(nn.Conv2d(k, k // 2, 3, padding=1, bias=False), nn.GroupNorm(num_groups, k // 2),
                                  nn.SiLU(), nn.Conv2d(k // 2, k, 1, bias=True))
        self.ln_x1, self.ln_x2, self.ln_out = nn.LayerNorm(k), nn.LayerNorm(k), nn.LayerNorm(k)
        self.head_conv = nn.Sequential(nn.Conv2d(k, k, 3, padding=1, bias=False), nn.GroupNorm(head_gn_groups, k),
                                       nn.SiLU(), nn.Conv2d(k, 1, 1, bias=True))
        nn.init.zeros_(self.head_conv[-1].bias)

    def forward(self, guidance: torch.Tensor, cost: torch.Tensor):
        B, _, H, W = guidance.shape
        x1 = self.ln_x1(self.proj_x1(guidance).flatten(2).transpose(1, 2))  # [B,HW,K]
        x2 = self.ln_x2(cost.flatten(2).transpose(1, 2))
        x2_id = self.proj_x2_id(cost).flatten(2).transpose(1, 2)
        g = torch.sigmoid(self.gate(cost)).flatten(2).transpose(1, 2)
        v = self.v(x2) * (1.0 + self.gate_scale * g)
        attn = (self.q(x1) @ self.k(x2).transpose(-2, -1) / (self.K ** 0.5)).softmax(dim=-1)
        y = self.ln_out(attn @ v + x2_id)
        logits = self.head_conv(y.transpose(1, 2).reshape(B, self.K, H, W)).reshape(B, H * W)
        return torch.sigmoid(logits), cost.min(dim=1).values.reshape(B, H * W)


@dataclass
class MoEOutput:
    anomaly_map: torch.Tensor  # [B,HW] sigmoid 概率（推理时再加 min_cost）
    loss_bal: torch.Tensor  # [] 两级负载均衡损失之和
    min_cost: torch.Tensor  # [B,HW]
    route_g: torch.Tensor  # [B,E_g] 第一级 softmax 概率（use_moe_g=False 时为空张量）
    route_c: torch.Tensor | None  # [B,E_c] 第二级路由概率（稠密期 / 无路由器时为 None）


def _top_k_mask(select: torch.Tensor, k: int) -> torch.Tensor:
    hard = torch.zeros_like(select)
    hard.scatter_(1, select.topk(k, dim=-1).indices, 1.0)
    return hard


class GuidedMoEFilter(nn.Module):
    def __init__(self, in_ch: int = 768, hid: int = 384, k: int = 150, n_experts_g: int = 3, n_experts_c: int = 3,
                 topk_g: int = 2, dense_warmup_epochs: int = 30, router_noise: bool = True, use_moe_g: bool = True,
                 use_router_c: bool = True, use_conv_gate: bool = True):
        super().__init__()
        self.n_g, self.n_c, self.topk_g = n_experts_g, n_experts_c, topk_g
        self.dense_warmup_epochs, self.use_moe_g, self.use_router_c = dense_warmup_epochs, use_moe_g, use_router_c
        guid_ch = in_ch + hid if use_moe_g else in_ch
        if use_moe_g:
            self.router_g = ConvRouter(in_ch, n_experts_g, add_noise=router_noise)
            self.experts_g = nn.ModuleList([GuidanceExpert(in_ch, hid) for _ in range(n_experts_g)])
        self.router_c = ConvRouter(guid_ch + k, n_experts_c, add_noise=router_noise)
        self.experts_c = nn.ModuleList([DenoiseExpert(guid_ch, k, gate_scale=0.1 if use_conv_gate else 0.0)
                                        for _ in range(n_experts_c)])

    def forward(self, guidance: torch.Tensor, cost: torch.Tensor, epoch: int) -> MoEOutput:
        B = guidance.shape[0]
        loss = guidance.new_zeros(())
        route_g = guidance.new_zeros(B, 0)
        if self.use_moe_g:
            select = F.softmax(self.router_g(guidance), dim=1)  # [B,E]
            hard = _top_k_mask(select, self.topk_g)
            mask = hard + (select - select.detach())  # 直通梯度
            outs = torch.stack([self.experts_g[i](guidance * mask[:, i].view(B, 1, 1, 1)) for i in range(self.n_g)])
            x = torch.einsum('be...,ebchw->bchw', select.view(B, self.n_g, 1, 1, 1), outs)
            # 官方此处乘的是 expert_num2(=第二级专家数)，不是 n_g；两者都是 3
            lb = (select.mean(0) * mask.mean(0)).mean() * self.n_c
            ent = -(select * torch.log(select + 1e-9)).sum(1).mean()
            loss = loss + lb + 0.01 * ent
            route_g = select
        else:
            x = guidance
        route_c = None
        if epoch < self.dense_warmup_epochs or not self.use_router_c:
            outs_c = [e(x, cost) for e in self.experts_c]
            prob = sum(o[0] for o in outs_c) / len(outs_c)
            min_cost = outs_c[-1][1]
        else:
            sel = F.softmax(self.router_c(torch.cat([x, cost], dim=1)), dim=1) + 1e-2
            sel = sel / sel.sum(1, keepdim=True)
            outs_c = [e(x, cost) for e in self.experts_c]
            prob = torch.einsum('be,ebh->bh', sel, torch.stack([o[0] for o in outs_c]))
            min_cost = outs_c[-1][1]
            loss = loss + (sel.mean(0) ** 2).sum() * self.n_c
            route_c = sel
        return MoEOutput(prob, loss, min_cost, route_g, route_c)

    def load_official_state_dict(self, sd: dict) -> None:
        """官方 `NonlinearMixtureRes.state_dict()` → 本模块（映射表见模块 docstring），strict=True。"""
        new = {}
        for key, val in sd.items():
            if key.startswith("router2.conv1."):
                nk = key.replace("router2.conv1.", "router_c.conv.", 1)
            elif key.startswith("router.conv1."):
                nk = key.replace("router.conv1.", "router_g.conv.", 1)
            elif key.startswith("models2."):
                nk = key.replace("models2.", "experts_c.", 1)
            elif key.startswith("models."):
                nk = key.replace("models.", "experts_g.", 1)
            else:
                raise KeyError(f"无法映射的官方键: {key}")
            new[nk] = val
        self.load_state_dict(new, strict=True)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
