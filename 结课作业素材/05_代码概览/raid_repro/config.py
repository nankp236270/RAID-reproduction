"""全局配置。对应任务书 阶段2 任务 2.0；字段含义见 docs/00 总方案。"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

from raid_repro.data.mvtec import CLASSES


@dataclass
class RaidConfig:
    data_root: str = "data/mvtec_ad"
    classes: tuple = tuple(CLASSES)
    resolution: int = 256
    feat_resolution: int = 448
    backbone: str = "dinov2_vits14"
    backbone_source: str = "hub"
    n_templates: int = 80
    all_template_classes: tuple = ("screw", "wood", "capsule", "toothbrush")
    n_sem_proto: int = 50
    k_sem: int = 5
    k_inst: int = 150
    feat_dim: int = 384
    grid: int = 32
    n_experts_g: int = 3
    n_experts_c: int = 3
    topk_g: int = 2
    dense_warmup_epochs: int = 30
    lambda_bal: float = 0.005
    focal_alpha: float = 0.5
    focal_gamma: float = 4.0
    lr: float = 1e-4
    batch_size: int = 16
    epochs: int = 100
    eval_every: int = 10
    eval_start: int = 30
    p_anomaly: float = 0.5
    n_anomaly_variants: int = 3
    seed: int = 0
    threads: int = 8
    num_workers: int = 2
    # 消融开关（阶段4，对应论文 Table 6 的 MoE_g / Router_C / Conv 门控）
    use_moe_g: bool = True
    use_router_c: bool = True
    use_conv_gate: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "RaidConfig":
        d = json.loads(s)
        names = {f.name for f in fields(cls)}
        d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**d)
