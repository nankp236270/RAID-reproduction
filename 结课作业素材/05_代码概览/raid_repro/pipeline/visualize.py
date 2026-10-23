"""曲线与定性图。对应任务书 阶段3 任务 3.5：loss 曲线、指标曲线、定性对比（输入/GT/独立实现）。"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from raid_repro.data.mvtec import load_image_rgb, load_mask  # noqa: E402

QUAL_CLASSES = ["bottle", "cable", "hazelnut", "pill", "screw", "tile", "grid", "zipper"]


def plot_loss(run, out_png, title=None):
    rows = list(csv.DictReader(open(Path(run) / "loss.csv")))
    e = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(e, [float(r["focal_loss"]) for r in rows], color="#1f77b4")
    ax[0].set(title="Focal loss", xlabel="epoch")
    ax[1].plot(e, [float(r["balance_loss"]) for r in rows], color="#d62728")
    ax[1].set(title="Load-balance loss (sum of two levels)", xlabel="epoch")
    fig.suptitle(f"{title or Path(run).name}  (source: {Path(run).name}/loss.csv)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _curve(run):
    pts = []
    for f in glob.glob(str(Path(run) / "metrics_epoch*.json")):
        m = json.load(open(f))
        e = int(re.findall(r"metrics_epoch(\d+)\.json", f)[0])
        pts.append((e, m["mean"]["i_auroc"] * 100, m["mean"]["p_auroc"] * 100))
    return sorted(pts)


def plot_metrics(runs: dict, out_png):
    """runs: {标签: run 目录}；每 10 epoch 的 I-AUROC / P-AUROC。"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for (label, run), col in zip(runs.items(), colors):
        pts = _curve(run)
        if not pts:
            continue
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"{label} ({Path(run).name})", color=col)
        ax[1].plot([p[0] for p in pts], [p[2] for p in pts], marker="o", label=label, color=col)
    ax[0].axhline(99.4, ls="--", color="gray", label="paper (99.4)")
    ax[1].axhline(98.6, ls="--", color="gray", label="paper (98.6)")
    ax[0].set(title="Image AUROC (%)", xlabel="epoch")
    ax[1].set(title="Pixel AUROC (%)", xlabel="epoch")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _key(p):
    return "/".join(str(p).replace("\\", "/").split("/")[-4:])


def plot_qualitative(repro_eval, data_root, out_png, classes=QUAL_CLASSES):
    """每个类取第一张异常测试图；三列：输入 / GT / 独立实现；热力图统一色标 0-1。"""
    df = pd.read_csv(Path(repro_eval) / "scores.csv")
    df["key"] = df["path"].map(_key)
    maps = np.load(Path(repro_eval) / "maps.npy", mmap_mode="r")
    classes = [c for c in classes if ((df["class"] == c) & (df["label"] == 1)).any()]
    fig, axes = plt.subplots(len(classes), 3, figsize=(6, 2 * len(classes)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(classes):
        row = df[(df["class"] == c) & (df["label"] == 1)].index[0]
        parts = df.loc[row, "key"].split("/")  # <class>/test/<defect>/<file>
        img_path = Path(data_root) / parts[0] / "test" / parts[2] / parts[3]
        mask_path = Path(data_root) / parts[0] / "ground_truth" / parts[2] / (Path(parts[3]).stem + "_mask.png")
        cols = [load_image_rgb(img_path, 256), load_mask(mask_path, 256), np.asarray(maps[row], dtype=np.float32)]
        for j, (im, t) in enumerate(zip(cols, ["input", "GT", "ours"])):
            ax = axes[r, j]
            if j == 0:
                ax.imshow(im)
            elif j == 1:
                ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(im, 0, 1), cmap="jet", vmin=0, vmax=1)
            ax.axis("off")
            if r == 0:
                ax.set_title(t, fontsize=8)
        axes[r, 0].text(-0.05, 0.5, c, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle(f"source: {Path(repro_eval).parent.name}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro_run", required=True)
    ap.add_argument("--data_root", default="data/mvtec_ad")
    ap.add_argument("--out_dir", default="reports/figures")
    ap.add_argument("--prefix", default="s3")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_loss(a.repro_run, out / f"{a.prefix}_loss.png")
    plot_metrics({"ours": a.repro_run}, out / f"{a.prefix}_metrics.png")
    plot_qualitative(Path(a.repro_run) / "eval_full", a.data_root, out / f"{a.prefix}_qualitative.png")


if __name__ == "__main__":
    main()


def _mean(path, keys=("i_auroc", "p_auroc")):
    m = json.load(open(path))["mean"]
    return [m[k] * 100 for k in keys]


def plot_ablation_bars(rows, out_png):
    """rows: [(标签, 本复现 metrics_full.json, 论文 (I-AUROC, P-AUROC))]；Table 6 子集柱状图。"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(rows))
    for j, (name, idx) in enumerate([("Image AUROC (%)", 0), ("Pixel AUROC (%)", 1)]):
        ours = [_mean(p)[idx] for _, p, _ in rows]
        paper = [q[idx] for _, _, q in rows]
        b1 = ax[j].bar(x - 0.2, paper, 0.4, label="paper (Table 6)", color="#b0b0b0")
        b2 = ax[j].bar(x + 0.2, ours, 0.4, label="ours", color="#1f77b4")
        for b in list(b1) + list(b2):
            ax[j].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.1f}", ha="center", fontsize=7)
        ax[j].set_xticks(x)
        ax[j].set_xticklabels([r[0] for r in rows], fontsize=8)
        ax[j].set_ylim(97.0, 100.0)
        ax[j].set_title(name)
    ax[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Table 6 subset (y-axis starts at 97.0). source: s4_retrieval_only / s4_ablate_id4,id6 / s3_repro_full_seed0 epoch50", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_templates(ours: dict, paper: dict, out_png):
    """ours/paper: {模板数: (I-AUROC, P-AUROC)}。"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, name in enumerate(["Image AUROC (%)", "Pixel AUROC (%)"]):
        ax[j].plot(list(paper), [v[j] for v in paper.values()], marker="s", color="#808080", label="paper (Table 5)")
        ax[j].plot(list(ours), [v[j] for v in ours.values()], marker="o", color="#1f77b4", label="ours (epoch100 model, inference-only)")
        ax[j].set(title=name, xlabel="templates per class")
    ax[0].legend(fontsize=7)
    fig.suptitle("Template count. source: s4_templates_{20,40,80}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
