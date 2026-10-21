"""校验 data/mvtec_ad 的完整性（对应阶段0 任务 0.2 步骤 3）。

期望值见 docs/01 §6：训练 3629、测试 1725（正常 467 / 异常 1258）、mask 1258。
"""
import sys
from pathlib import Path

from PIL import Image

ROOT = Path("data/mvtec_ad")
TRAIN = {"bottle": 209, "cable": 224, "capsule": 219, "carpet": 280, "grid": 264, "hazelnut": 391,
         "leather": 245, "metal_nut": 220, "pill": 267, "screw": 320, "tile": 230,
         "toothbrush": 60, "transistor": 213, "wood": 247, "zipper": 240}
TOTAL = {"train": 3629, "good": 467, "anom": 1258, "mask": 1258}


def imgs(d: Path):
    return sorted(d.glob("*.png")) if d.is_dir() else []


def main() -> int:
    errors: list[str] = []
    rows, tot = [], dict.fromkeys(TOTAL, 0)
    extra = [p.name for p in ROOT.iterdir() if p.is_dir() and p.name not in TRAIN]
    if extra:
        errors.append(f"多余目录: {extra}")
    for c, n_train in TRAIN.items():
        tr = imgs(ROOT / c / "train" / "good")
        good = imgs(ROOT / c / "test" / "good")
        anom, masks = 0, 0
        for dd in sorted((ROOT / c / "test").glob("*")):
            if dd.name == "good" or not dd.is_dir():
                continue
            for p in imgs(dd):
                anom += 1
                m = ROOT / c / "ground_truth" / dd.name / f"{p.stem}_mask.png"
                if m.exists():
                    masks += 1
                else:
                    errors.append(f"缺 mask: {m}")
        for p in tr + good + [x for dd in (ROOT / c / "test").glob("*") if dd.name != "good" and dd.is_dir() for x in imgs(dd)]:
            try:
                with Image.open(p) as im:
                    im.load()
                    if im.mode not in ("RGB", "L"):
                        errors.append(f"模式异常 {p}: {im.mode}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"无法打开 {p}: {e}")
        if len(tr) != n_train:
            errors.append(f"{c} 训练张数 {len(tr)} != {n_train}")
        rows.append((c, len(tr), len(good), anom, masks))
        for k, v in zip(TOTAL, (len(tr), len(good), anom, masks)):
            tot[k] += v
    for k, v in TOTAL.items():
        if tot[k] != v:
            errors.append(f"总计 {k}: {tot[k]} != {v}")
    lines = ["| 类别 | 训练 | 测试正常 | 测试异常 | mask |", "|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    lines.append(f"| **合计** | {tot['train']} | {tot['good']} | {tot['anom']} | {tot['mask']} |")
    lines += ["", *[f"- ERROR: {e}" for e in errors], "ALL CHECKS PASSED" if not errors else "CHECKS FAILED"]
    out = "\n".join(lines)
    print(out)
    Path("experiments/benchmarks").mkdir(parents=True, exist_ok=True)
    Path("experiments/benchmarks/mvtec_verify.md").write_text(out + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
