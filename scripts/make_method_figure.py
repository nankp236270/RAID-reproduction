"""生成方法示意图 reports/figures/method_overview.png（文字框图，非论文原图）。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

boxes = [
    ("Input image\n448x448", 0.02),
    ("DINOv2-S/14\n32x32 patch tokens\n+ CLS", 0.17),
    ("Hierarchical\nvector DB\nclass proto -> 50 semantic\nproto -> instance tokens", 0.34),
    ("Cost volume C\n(1 - cos, top-150)\n+ prototype guidance", 0.55),
    ("Guided MoE filter\nL1: MoE_g (guidance)\nL2: cross-attn denoise\nexperts + router", 0.74),
]
fig, ax = plt.subplots(figsize=(11, 2.8))
ax.axis("off")
for text, x in boxes:
    w = 0.14 if x < 0.3 else 0.17
    ax.add_patch(FancyBboxPatch((x, 0.25), w, 0.5, boxstyle="round,pad=0.01", fc="#e8f0fa", ec="#1f77b4"))
    ax.text(x + w / 2, 0.5, text, ha="center", va="center", fontsize=7.5)
xs = [0.16, 0.31, 0.52, 0.72]
for x in xs:
    ax.annotate("", xy=(x + 0.02, 0.5), xytext=(x, 0.5), arrowprops=dict(arrowstyle="->"))
ax.add_patch(FancyBboxPatch((0.93, 0.35), 0.06, 0.3, boxstyle="round,pad=0.01", fc="#fdecea", ec="#d62728"))
ax.text(0.96, 0.5, "map =\nsigmoid(M)\n+ min_k C", ha="center", va="center", fontsize=6.5)
ax.annotate("", xy=(0.93, 0.5), xytext=(0.91, 0.5), arrowprops=dict(arrowstyle="->"))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.suptitle("RAID pipeline overview (redrawn schematic; sources: docs/01 sec.1-2)", fontsize=9)
fig.savefig("reports/figures/method_overview.png", dpi=150, bbox_inches="tight")
