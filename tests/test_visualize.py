from pathlib import Path

import pytest

from raid_repro.pipeline import visualize as V

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "experiments" / "runs" / "s1_official_smoke_seed0"


def test_loss_and_metrics_plots(tmp_path):
    if not (SMOKE / "loss.csv").exists():
        pytest.skip("缺少冒烟产物")
    V.plot_loss(SMOKE, tmp_path / "l.png")
    V.plot_metrics({"smoke": SMOKE}, tmp_path / "m.png")
    assert (tmp_path / "l.png").stat().st_size > 5000 and (tmp_path / "m.png").stat().st_size > 5000


def test_qualitative_plot(tmp_path, data_root):
    if not (SMOKE / "eval_full" / "maps.npy").exists():
        pytest.skip("缺少冒烟产物")
    V.plot_qualitative(SMOKE / "eval_full", SMOKE / "eval_full", data_root, tmp_path / "q.png", classes=["bottle", "toothbrush"])
    assert (tmp_path / "q.png").stat().st_size > 5000
