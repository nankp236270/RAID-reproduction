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
def baseline_run() -> Path:
    p = ROOT / "experiments" / "runs" / "s1_official_full_seed0"
    if not (p / "checkpoints" / "epoch100.pth").exists():
        pytest.skip("缺少阶段1全量基线产物")
    return p
