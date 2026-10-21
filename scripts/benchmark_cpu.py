"""CPU 性能基准（对应阶段0 任务 0.4）。

用法: python scripts/benchmark_cpu.py [官方代码目录，默认 official/RAID/RAID]
结果写入 experiments/benchmarks/cpu_benchmark.json。
"""
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel

torch.set_num_threads(8)
# 官方代码硬编码 .cuda()；基准里临时置为空操作（正式补丁见阶段1任务1.2）
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
faiss.omp_set_num_threads(8)
OFFICIAL = sys.argv[1] if len(sys.argv) > 1 else "official/RAID/RAID"
sys.path.insert(0, OFFICIAL)
from src.moe1 import NonlinearMixtureRes  # noqa: E402


def med(fn, warm=2, n=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


res: dict = {"threads": 8}
# 1. DINOv2-s 448
m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
for bs in (1, 8, 16):
    x = torch.randn(bs, 3, 448, 448)
    with torch.no_grad():
        res[f"dinov2s_448_bs{bs}_s"] = med(lambda: m(pixel_values=x), warm=2, n=5)
    print(f"dinov2 bs{bs}", res[f"dinov2s_448_bs{bs}_s"], flush=True)
# 2. 官方 MoE 一步 fwd+bwd+Adam（epoch>=30 走 router2 分支，两种都测）
net = NonlinearMixtureRes(3, 3, 768, 384, 150, 1024, "top1", strategy="top1")
opt = torch.optim.Adam(net.parameters(), lr=1e-4)
feat = torch.randn(16, 768, 32, 32)
match = torch.rand(16, 150, 32, 32)


def step(epoch):
    def f():
        opt.zero_grad()
        out, loss, _, _ = net(feat, match, epoch)
        (out.mean() + 0.005 * loss).backward()
        opt.step()
    return f


res["moe_step_epoch<30_s"] = med(step(0), warm=1, n=3)
res["moe_step_epoch>=30_s"] = med(step(30), warm=1, n=3)
print("moe", res["moe_step_epoch<30_s"], res["moe_step_epoch>=30_s"], flush=True)
# 3. faiss
rng = np.random.default_rng(0)
xb = rng.standard_normal((20000, 384)).astype("float32")
xb /= np.linalg.norm(xb, axis=1, keepdims=True)
xq = xb[rng.choice(20000, 1024, replace=False)] + 0.05 * rng.standard_normal((1024, 384)).astype("float32")
q = faiss.IndexFlatL2(384)
ivf = faiss.IndexIVFFlat(q, 384, 50)
ivf.train(xb); ivf.add(xb); ivf.nprobe = 5
flat = faiss.IndexFlatL2(384); flat.add(xb)
res["faiss_ivf_k150_1024q_s"] = med(lambda: ivf.search(xq, 150), warm=1, n=3)
res["faiss_flat_k150_1024q_s"] = med(lambda: flat.search(xq, 150), warm=1, n=3)
print("faiss", res["faiss_ivf_k150_1024q_s"], res["faiss_flat_k150_1024q_s"], flush=True)
res["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
# 外推
fb = res["dinov2s_448_bs16_s"]
ret = 16 * res["faiss_ivf_k150_1024q_s"]
for tag in ("<30", ">=30"):
    per_step = fb + res[f"moe_step_epoch{tag}_s"] + ret + 1.0
    res[f"official_epoch_s_{tag}"] = 227 * per_step
res["official_100ep_h"] = (30 * res["official_epoch_s_<30"] + 70 * res["official_epoch_s_>=30"]) / 3600
Path("experiments/benchmarks").mkdir(parents=True, exist_ok=True)
Path("experiments/benchmarks/cpu_benchmark.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res, indent=2, ensure_ascii=False))
