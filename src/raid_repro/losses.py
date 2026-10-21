"""损失。对应论文 §3.5 / 官方 `src/loss.py: BinaryFocalLoss`（alpha=0.5, gamma=4，作用在 sigmoid 之后的概率上）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.5, gamma: float = 4.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(prob, target, reduction="none")
        pt = torch.exp(-bce)
        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()
