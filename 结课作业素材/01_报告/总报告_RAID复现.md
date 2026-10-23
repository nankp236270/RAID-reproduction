# RAID（Retrieval-Augmented Anomaly Detection）论文复现总报告

- 复现对象：RAID，CVPR 2026；MVTec-AD 15 类全量多类设置。
- 执行：Claude Sonnet（规划由 Fable 完成，见 `docs/`）。时间：2026-10-21 至 2026-10-23。
- 结论一句话：独立实现在两项主指标上与论文差距分别为 0.8（I-AUROC）和 0.9（P-AUROC），落在验收线 1.0 以内，判定**通过**；次指标 P-AP 低 4.3；消融中分层检索、`min_k C` 项与模板数方向被复现，MoE 各组件对 AUROC 的作用**没有**被复现。

## 1. 摘要
本项目在无 GPU 的 CPU 机器上独立实现了 RAID 全流程（DINOv2 特征、三层向量库与分层检索、引导 MoE 滤波器、合成异常训练、7 项指标评测），并在 MVTec-AD 上训练 100 epoch。最终 15 类均值：I-AUROC 98.6、P-AUROC 97.7、P-AP 67.4、AUPRO 93.5，对应论文 99.4、98.6、71.7、95.6。模块级数值与官方代码对拍一致（检索距离最大差 9.8e-7，端到端异常图最大差 1.7e-5）。消融方面，分层检索比平铺快 7.2 倍且精度相当；推理时加 `min_k C` 带来 I-AUROC +1.6、P-AUROC +2.6；但去掉 MoE_g 或 Router_C 后 AUROC 没有下降，仅检索基线也比论文的更强。所有结果为单 seed。

## 2. 论文方法概述
流程图见 `reports/figures/method_overview.png`（自绘示意，非论文原图）。详细的论文精读与官方代码解读见 `docs/01_论文精读与代码解读.md` §1-2。

![方法示意](../02_图/method_overview.png)

要点：
1. 448×448 输入经 DINOv2-S/14 得到 32×32 个 384 维 patch 特征与 CLS。
2. 三层向量库：类别原型（CLS 均值）→ 每类 50 个语义原型（K-means）→ 实例 token（倒排表）。检索时先取最近的 5 个语义原型的表，再取代价（1 - cos）最小的 150 个实例，得到代价体 C。
3. 引导 MoE 滤波器：第一级 MoE_g 用语义原型做引导，第二级是交叉注意力去噪专家加卷积门控/路由；前 30 epoch 稠密平均，之后才用路由权重。
4. 输出为 sigmoid(M) + min_k C；图像得分取 1024 个响应中最大的 1% 的均值；异常图双线性上采样到 256 并做 σ=4 的高斯平滑。
5. 训练：合成异常（Perlin 噪声）+ BinaryFocal（α=0.5，γ=4）+ 0.005×负载均衡损失，Adam，lr 1e-4，batch 16，100 epoch。

## 3. 复现设置
### 3.1 硬件与软件
| 项目 | 值 |
|---|---|
| CPU | Intel i7-14700，容器内可用 12 核；32 GB 内存；无 GPU |
| Python / PyTorch / NumPy | 3.10.12 / 2.12.1（CPU）/ 2.2.6 |
| faiss-cpu / scikit-learn / OpenCV | 1.15.1 / 1.7.2 / 5.0.0 |
| 依赖锁定 | `docs/环境/requirements_lock.txt` |
| 数据 | MVTec-AD：训练 3629，测试 467 正常 + 1258 异常，1258 个 mask；来源为 HF 镜像 `foersben/mvtec-ad`，校验见 `reports/阶段0_环境与数据准备报告.md` |
| 训练线程 | 10 线程，seed 0，单次运行 |

### 3.2 与论文/官方设置的差异
完整清单见 `docs/执行偏离记录.md`（13 条）与 `docs/01_论文精读与代码解读.md` §4（Q1-Q22）。对结果可能有影响的几条：

| 差异 | 说明 | 可能影响 |
|---|---|---|
| 缓存的合成异常（偏离记录 #13，Q10/Q16） | 每张训练图 1 个干净 + 3 个固定异常变体，官方为在线逐 epoch 合成 | 异常多样性更低，可能压低指标、削弱 MoE 的作用；未做对照 |
| 模板抽样（Q17） | 每类 80 张模板，与官方抽到的具体图不同 | 小，未量化 |
| DINOv2 加载（Q21） | 使用 torch.hub 版本（`interpolate_offset=0.1`），与官方一致；HF 版默认不等价 | 无（已核对） |
| 语义原型不做单位范数归一化（Q15 修正） | 官方中心范数实测 0.80-0.97，原样使用 | 无（与官方一致） |
| 检索实现（偏离记录 #8，Q20） | 官方 faiss IVF 在 CPU 上太慢，独立实现用 IVF 式 torch 检索，对拍 Jaccard 1.0 | 无 |
| 单 seed、CPU 数值精度 | 没有多次重复 | 0.2 个百分点以内的差异不可分辨 |

## 4. 主结果
### 4.1 与论文对比（MVTec-AD 15 类均值，%）
| 指标 | 论文 RAID | 独立实现（epoch 100） | 差距 |
|---|---|---|---|
| I-AUROC（主） | 99.4 | 98.6 | -0.8 |
| P-AUROC（主） | 98.6 | 97.7 | -0.9 |
| I-AP | 99.8 | 99.3 | -0.5 |
| I-F1max | 98.7 | 97.5 | -1.2 |
| P-AP | 71.7 | 67.4 | -4.3 |
| P-F1max | 68.5 | 65.8 | -2.7 |
| AUPRO | 95.6 | 93.5 | -2.1 |

来源：`experiments/runs/s3_repro_full_seed0/eval_full/metrics_full.json`。论文数字见 `docs/01_论文精读与代码解读.md` Table 1 记录。判定（docs/02 §2.1）：两项主指标差距均 ≤ 1.0，**通过**；P-AUROC 只有 0.1 的余量。主结果按预先约定使用 epoch 100，没有挑选 checkpoint；epoch 40（按评测选出的 best）的 7 项指标为 99.1 / 99.6 / 98.3 / 98.3 / 67.9 / 65.8 / 94.7，仅作参考。

### 4.2 分类别（epoch 100，%）
| 类别 | I-AUROC | P-AUROC | P-AP | AUPRO |
|---|---|---|---|---|
| bottle | 100.0 | 98.9 | 87.3 | 96.2 |
| cable | 97.2 | 95.6 | 58.8 | 88.7 |
| capsule | 96.7 | 99.0 | 59.2 | 96.7 |
| carpet | 99.9 | 99.5 | 81.4 | 98.4 |
| grid | 100.0 | 99.4 | 49.5 | 97.1 |
| hazelnut | 100.0 | 99.6 | 82.5 | 97.7 |
| leather | 100.0 | 99.1 | 47.2 | 96.6 |
| metal_nut | 100.0 | 96.4 | 75.5 | 95.5 |
| pill | 98.9 | 99.2 | 81.5 | 97.6 |
| screw | 94.4 | 98.9 | 53.1 | 94.8 |
| tile | 99.9 | 98.8 | 89.3 | 96.1 |
| toothbrush | 99.7 | 99.3 | 65.9 | 97.0 |
| transistor | 95.9 | 89.3 | 55.8 | 69.3 |
| wood | 97.5 | 96.2 | 76.5 | 93.3 |
| zipper | 99.4 | 96.1 | 48.0 | 88.2 |
| **均值** | 98.6 | 97.7 | 67.4 | 93.5 |

来源：`experiments/runs/s3_repro_full_seed0/eval_full/results.md`（含 I-AP、I-F1max、P-F1max 全部 7 项）。论文逐类数字不可得，本表不与论文逐类并排。差距集中在 transistor（P-AUROC 89.3、AUPRO 69.3）、screw（I-AUROC 94.4）、cable、zipper、capsule。

### 4.3 曲线与定性图
- 训练损失：`reports/figures/s3_loss.png`（来源 `s3_repro_full_seed0/loss.csv`）。
- 主指标随 epoch：`reports/figures/s3_metrics.png`（来源 `metrics_epoch*.json`，虚线为论文值）。指标在 epoch 30-60 最好（I-AUROC 99.0-99.1，P-AUROC 98.3-98.4），之后缓慢下降，epoch 100 最低；原因未验证。
- 定性图：`reports/figures/s3_qualitative.png`（8 类各 1 张，输入 / GT / 本复现）。bottle、hazelnut、tile、grid 的位置与 GT 吻合；pill、screw、zipper 所选样本响应弱。

![主指标曲线](../02_图/s3_metrics.png)

### 4.4 资源与耗时
| 项目 | 值 |
|---|---|
| 主运行训练 | 100 epoch，19.6 h，约 11-13 min/epoch，峰值 RSS 7.8 GB |
| 完整评测 | 约 290 s |
| 磁盘 | 见 §9.2 |

## 5. 消融结果
详见 `reports/阶段4_消融与分析报告.md`。全部单 seed。

### 5.1 Table 6 子集（%）
| 设置 | I-AUROC | P-AUROC | P-AP | 论文 I / P-AUROC |
|---|---|---|---|---|
| ID0 仅检索 | 98.85 | 97.70 | 58.5 | 97.9 / 97.5 |
| ID6 去 MoE_g 与 Router_C（50 epoch） | 99.05 | 98.55 | 68.7 | 98.0 / 97.5 |
| ID4 去 MoE_g（50 epoch） | 99.00 | 98.45 | 68.9 | 99.1 / 98.1 |
| ID7 完整（epoch 50） | 98.96 | 98.37 | 67.9 | 99.4 / 98.6 |

来源：`s4_ablate_retrieval_only`、`s4_ablate_id6_seed0`、`s4_ablate_id4_seed0` 的 `eval_full*/metrics_full.json` 与 `s3_repro_full_seed0/eval_full_epoch50`。图：`reports/figures/s4_ablation_bars.png`。

趋势判定（docs/02 §2.4）：ID0 < ID7 成立；ID4 < ID7 不成立；ID6 < ID4 不成立。成立 1 条，判"失败"档。ID4/ID6/ID7 的 AUROC 相差不超过 0.2，单 seed 下无法区分。能够确认的只有：滤波器明显提高了像素级精度-召回（P-AP 58.5 → 约 68），而对 AUROC 几乎没有增益。

![Table 6 子集](../02_图/s4_ablation_bars.png)

### 5.2 Table 5 子集：模板数（推理类近似，用 epoch 100 模型换库，未重训）
| 模板数 | I-AUROC | P-AUROC | 论文 I / P-AUROC |
|---|---|---|---|
| 20 | 98.4 | 97.6 | 98.1 / 97.7 |
| 40 | 98.3 | 97.6 | 98.7 / 97.8 |
| 80 | 98.6 | 97.7 | 99.4 / 98.6 |

趋势单调不降（允许 0.2 噪声）成立，但幅度（0.2）远小于论文（1.3）。图：`reports/figures/s4_templates.png`。

### 5.3 Table 4 子集与论文-代码差异
| 设置 | I-AUROC | P-AUROC | P-AP | 单图检索中位数(s) |
|---|---|---|---|---|
| 分层检索（主结果） | 98.6 | 97.7 | 67.4 | 0.048 |
| 平铺检索 | 98.7 | 97.7 | 67.3 | 0.350 |
| 去掉 `+ min_k C`（Q6） | 97.0 | 95.1 | 57.6 | 0.049 |
| k_sem = 20 | 98.7 | 97.7 | 67.3 | 0.122 |

分层检索耗时是平铺的 1/7.2，精度差 ≤ 0.1，满足判定标准。去掉 `min_k C` 使 P-AP 降 9.8，说明官方代码中的这一步对结果至关重要。`k_sem=20` 没有可测量的收益。

## 6. 对拍结果（来自阶段 2）
独立实现与官方代码（CPU 移植版，commit `e9d766e`）逐模块对拍；使用的是短训练的参照 checkpoint（bottle + toothbrush，4 epoch），不是本次全量训练的模型。80 个用例全部通过，行覆盖率 90%。

| 模块 | 容差 | 结果 |
|---|---|---|
| DINOv2 特征 | 余弦相似度 > 0.9999 或 max abs diff < 1e-4 | 通过 |
| 分层检索距离 | max abs diff < 1e-4，Jaccard ≥ 0.98，原型 id 一致率 ≥ 99.5% | 9.8e-7 / 1.0000 / 1.0000 |
| 引导 MoE 滤波器 | 异常图 < 1e-4，loss < 1e-5 | 6 组全部通过 |
| 损失与指标 | focal < 1e-6，7 项指标 < 1e-4（AUPRO < 1e-3） | 通过 |
| 端到端推理 | map < 1e-3，score < 1e-3 | 1.7e-5 / 1.2e-7，类别预测一致 |

来源与完整表：`reports/阶段2_核心模块复现报告.md` §3-5。

## 7. 问题、教训与局限
**问题与教训**
- faiss CPU IVF 在真实向量库上单图 0.4-27 秒，阶段 0 用随机向量做的基准（0.02 秒）具有误导性；检索性能基准必须用真实库。
- CPU 上 `from_numpy` 与 `.float()` 不拷贝，官方代码中对特征的原位替换会连带改掉引导特征（Q15），在 CPU 上必须 `.clone()`。
- 官方语义原型是单位向量的均值，范数 0.80-0.97，文档中"单位范数"的说法经实测更正。
- 阶段 3 的冒烟与测速晚于全量训练才补跑，没有起到事前验证的作用（见阶段 3 报告 §2）。
- 阶段 4 的 ID6 训练和推理类实验链结束后，我没有及时接着推进，空等了数小时，只影响总耗时。

**局限**
1. 单 seed、单次运行，0.2 个百分点以内的差异不可分辨；没有做方差估计。
2. 合成异常是缓存的固定变体，不是官方的在线合成；其对结果的影响没有对照实验。
3. 模板数实验是推理类近似，没有为每档重训。
4. 对拍使用的是短训练的参照 checkpoint，没有对全量训练出的模型再做逐模块对拍。
5. 本报告只覆盖 MVTec-AD；论文的其他数据集（如 VisA）、少样本设置未做。
6. 可选消融 ID2（去卷积门控）未做。
7. 论文只给均值，没有逐类数字，因此分类别结果无法与论文逐类比较。
8. P-AUROC 与主指标验收线的余量只有 0.1；ID0 基线比论文强的原因、指标后期缓慢下降的原因均未验证。

## 8. 复现命令清单
在项目根目录执行；耗时为本机实测量级。

```bash
# 阶段 0：环境与数据
uv venv --system-site-packages .venv && source .venv/bin/activate
uv pip install -r docs/环境/requirements_lock.txt
python scripts/download_mvtec.py 6          # 数据放到 data/mvtec_ad（约 5 GB，参数为下载线程数）
python scripts/verify_mvtec.py              # 校验类别数与张数

# 阶段 2：测试与覆盖率（约 10 分钟，2 线程）
RAID_TEST_THREADS=2 pytest tests/ --cov=src/raid_repro

# 阶段 3：特征缓存、向量库、训练、评测、出图
RAID_THREADS=10 scripts/run_bg.sh s3_cache python -m raid_repro.pipeline.cache_features \
  --data_root data/mvtec_ad --out cache/mvtec --n_anomaly_variants 3 --seed 0 --threads 10
python -m raid_repro.pipeline.build_db --cache cache/mvtec --out cache/mvtec/db_seed0 \
  --n_templates 80 --seed 0 --train_cost
RAID_THREADS=10 scripts/run_bg.sh s3_repro_full_seed0 python -m raid_repro.pipeline.train \
  --config configs/mvtec_full.json --cache cache/mvtec --db cache/mvtec/db_seed0 \
  --run s3_repro_full_seed0 --threads 10                       # 约 20 小时
python -m raid_repro.pipeline.evaluate --run experiments/runs/s3_repro_full_seed0 \
  --ckpt epoch100 --cache cache/mvtec --db cache/mvtec/db_seed0 --seed 0 --save_maps
python -m raid_repro.pipeline.visualize --repro_run experiments/runs/s3_repro_full_seed0

# 阶段 4：消融（训练类各约 3 小时，串行执行）
python -m raid_repro.pipeline.train --config configs/mvtec_full.json --cache cache/mvtec \
  --db cache/mvtec/db_seed0 --run s4_ablate_id4_seed0 --epochs 50 --eval_every 50 \
  --eval_start 50 --ablation id4_no_moe_g --threads 10
python -m raid_repro.pipeline.train --config configs/mvtec_full.json --cache cache/mvtec \
  --db cache/mvtec/db_seed0 --run s4_ablate_id6_seed0 --epochs 50 --eval_every 50 \
  --eval_start 50 --ablation id6_no_moe_g_no_router_c --threads 10
python -m raid_repro.pipeline.evaluate --run experiments/runs/s4_ablate_id4_seed0 --ckpt epoch50 \
  --cache cache/mvtec --db cache/mvtec/db_seed0 --seed 0   # ID6、ID7(epoch50) 同理
python -m raid_repro.pipeline.evaluate --run experiments/runs/s3_repro_full_seed0 --ckpt epoch100 \
  --cache cache/mvtec --db cache/mvtec/db_seed0 --seed 0 --retrieval_only \
  --out experiments/runs/s4_ablate_retrieval_only/eval_full
python -m raid_repro.pipeline.build_db --cache cache/mvtec --out cache/mvtec/db_t20_seed0 --n_templates 20 --seed 0
#   其余推理类实验：--retrieval flat、--no_add_min_cost、--k_sem 20、--db db_t40_seed0 等同上换参数
```

训练和评测均在 `scripts/run_bg.sh` 下后台运行，`scripts/watchdog.sh` 负责异常告警。注意各步骤的 `--out` 目录需与 §10 文件索引一致。

## 9. 附录
### 9.1 验收一览
| 阶段 | 结果 | 报告 |
|---|---|---|
| 0 环境与数据 | 通过 | `reports/阶段0_环境与数据准备报告.md` |
| 1 参照实现 CPU 移植 | 通过 | `reports/阶段1_参照实现CPU移植报告.md` |
| 2 核心模块与对拍 | 通过 | `reports/阶段2_核心模块复现报告.md` |
| 3 端到端训练与评测 | 通过（主指标差距 0.8 / 0.9） | `reports/阶段3_端到端复现报告.md` |
| 4 消融与分析 | 部分通过（趋势 1/3；分层检索、模板数、Q6 成立） | `reports/阶段4_消融与分析报告.md` |

### 9.2 磁盘占用（`du -sh`，2026-10-23）
| 目录 | 大小 |
|---|---|
| `cache/mvtec`（特征缓存 + 向量库） | 23 GB |
| `data/mvtec_ad` | 5.0 GB |
| `experiments` | 1.6 GB |
| `official`、`reports`、`logs` | 均 < 2 MB |
| 项目目录合计（含 `.venv`） | 30 GB（上限 40 GB） |

收尾时删除了主运行的 `epoch90.pth`、`last.pth`，保留 `epoch50.pth`（消融参照）、`epoch100.pth`（主结果）、`best.pth`；`experiments/runs/s1_official_smoke_seed0/` 保留，因为对拍测试以它作为参照产物。

## 10. 文件索引
| 内容 | 路径 |
|---|---|
| 独立实现源码 | `src/raid_repro/` |
| 测试 | `tests/`，对拍在 `tests/parity/` |
| 主运行 | `experiments/runs/s3_repro_full_seed0/`（`loss.csv`、`metrics_epoch*.json`、`eval_full/`、`eval_full_best/`、`eval_full_epoch50/`、`config.json`） |
| 消融运行 | `experiments/runs/s4_ablate_retrieval_only/`、`s4_ablate_id4_seed0/`、`s4_ablate_id6_seed0/` |
| 推理类实验 | `experiments/runs/s4_templates_20/`、`s4_templates_40/`、`s4_templates_80/`、`s4_retrieval_hier/`、`s4_retrieval_flat/`、`s4_no_add_min_cost/`、`s4_ksem20/` |
| 图 | `reports/figures/method_overview.png`、`s3_loss.png`、`s3_metrics.png`、`s3_qualitative.png`、`s4_ablation_bars.png`、`s4_templates.png` |
| 参照实现（官方 CPU 移植） | `official/RAID/`，补丁说明 `official/CPU_PATCH_NOTES.md` |
| 方案与记录 | `docs/00_复现总方案.md`、`docs/01_论文精读与代码解读.md`、`docs/执行偏离记录.md` |
| 运行日志 | `logs/journal.md` |
