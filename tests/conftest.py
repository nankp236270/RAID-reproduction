import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(int(os.environ.get("RAID_TEST_THREADS", 8)))


@pytest.fixture(scope="session")
def data_root() -> Path:
    p = ROOT / "data" / "mvtec_ad"
    if not (p / "bottle").exists():
        pytest.skip("缺少 data/mvtec_ad")
    return p


@pytest.fixture(scope="session")
def official_root() -> Path:
    p = ROOT / "official" / "RAID" / "RAID"
    if not p.exists():
        pytest.skip("缺少官方代码")
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    return p


@pytest.fixture(scope="session")
def ref_run() -> Path:
    """阶段 1 参照实现的冒烟运行（bottle+toothbrush，4 epoch）：对拍用的 checkpoint / 向量库 / 评测产物。"""
    p = ROOT / "experiments" / "runs" / "s1_official_smoke_seed0"
    if not (p / "checkpoints" / "epoch4.pth").exists():
        pytest.skip("缺少阶段1参照运行产物")
    return p
