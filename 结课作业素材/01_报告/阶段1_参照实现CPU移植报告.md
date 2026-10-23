# 阶段 1：参照实现（官方代码）CPU 移植 报告

- 执行者：Claude Sonnet
- 时间：2026-10-21
- 验收结论：**通过**（补丁完整可追溯；冒烟、断点续训、完整评测脚本均验证通过；差异清单已核对）
- 对应任务书：docs/阶段任务书/阶段1_参照实现CPU移植.md

## 1. 本阶段目标与范围
把官方代码（commit `e9d766e`）移植到本机 CPU，使其可以冒烟运行、断点续训并产出完整评测，作为阶段 2 逐模块数值对拍的**参照实现**；同时核对论文与代码的差异。本复现的主体是阶段 2-4 的独立实现，其结果直接与论文数字对比，官方代码不做全量训练。

## 2. 做了什么
- 1.1：克隆并固定 commit `e9d766e`，去掉嵌套 `.git`；补丁前基准提交 `c9772da`（`official/OFFICIAL_COMMIT.txt`）。
- 1.2：CPU 补丁，原则"只改设备、路径、依赖兼容、评测频率、日志与断点续训，不改算法与超参"。逐文件逐处说明见 `official/CPU_PATCH_NOTES.md`。要点：
  - 去掉全部 GPU 调用；`--device` 默认 `cpu`；
  - **修复 CPU 内存别名 bug（Q15）**：`feature_guidence` 加 `.clone()`；
  - 新增 `--classes --n_templates --eval_every --eval_start --dense_warmup_epochs --out --resume --num_workers --threads`，`loss.csv`、checkpoint、`metrics_epoch{e}.json`、`config.json`、`vectordb/<class>.npz`；
  - 新增 `eval_full_mvtec.py`（7 项指标 + 异常图）与 `dataset/aug_compat.py`（imgaug 的 opencv/PIL 等价实现）；
  - **检索引擎替换**：faiss 的 CPU IVF 检索改为等价的 `TorchIVF`（见 §4.2）。
- 1.3：冒烟测试、断点续训、完整评测脚本验证（§4.1）。
- 1.4：`docs/01` 的 Q1-Q18 已加"阶段 1/2 核对结果"列，并新增 Q19-Q22。

## 3. 产物清单
| 产物 | 路径 |
|---|---|
| 参照实现（补丁后） | `official/RAID/` |
| 补丁说明 | `official/CPU_PATCH_NOTES.md` |
| 冒烟运行 | `experiments/runs/s1_official_smoke_seed0/`（`loss.csv`、`metrics_epoch1-4.json`、`eval_full/`） |

## 4. 结果
### 4.1 冒烟测试（bottle+toothbrush，模板 20，bs 8，3 epoch，dense_warmup=2）
退出码 0；`metrics_epoch1-3.json` 均生成；loss 无 NaN；第 3 个 epoch（0 起算 epoch=2）日志出现 `router enabled at epoch 2`。每 epoch（34 步）约 111 s，峰值 RSS 2130 MB。

| e | I-AUROC | P-AUROC | P-AP |
|---|---|---|---|
| 1 | 99.4 | 99.4 | 75.6 |
| 2 | 99.6 | 99.4 | 76.4 |
| 3 | 99.6 | 99.5 | 76.9 |
| 4（续训） | 99.6 | 99.5 | 76.8 |

- 断点续训：`--resume --epochs 4` 从已完成的 3 个 epoch 继续，复用向量库，`loss.csv` 追加；续训后指标与续训前一致。
- `eval_full_mvtec.py` 7 项指标（epoch4，两类均值）：I-AUROC 99.6 / I-AP 99.8 / I-F1max 98.4 / P-AUROC 99.5 / P-AP 76.8 / P-F1max 77.6 / AUPRO 97.0；其中 I-AUROC、P-AUROC、P-AP 与训练内评测逐类一致。
- 说明：这只是 2 个较简单类别、3-4 个 epoch 的功能性验证，不代表全量水平。
来源：`experiments/runs/s1_official_smoke_seed0/{loss.csv,metrics_epoch*.json,eval_full/results.md}`

### 4.2 检索引擎等价性与速度
官方检索用 faiss `IndexIVFFlat`（GPU 上很快）。CPU 上 faiss 逐向量扫描倒排表，真实向量库（8-33 万 token、k=150）下单图检索很慢，对评测（1725 张）和对拍都不可接受，因此补丁里换成 `TorchIVF`：聚类中心仍由 faiss 训练，检索按倒排表分组做矩阵乘 + 逐表 top-k 再合并，与"在 nprobe 个最近倒排表的并集内精确取 top-k"严格等价。

实测（真实向量库，1024 个查询，k=150，2 线程、机器有负载）：

| 类别 | nprobe | 距离 max abs diff | 候选集 Jaccard | faiss | TorchIVF |
|---|---|---|---|---|---|
| bottle | 5 | 1.13e-6 | 1.0000 | 0.55 s | 0.19 s |
| bottle | 20 | 1.13e-6 | 1.0000 | 2.06 s | 0.50 s |
| screw | 5 | 1.07e-6 | 1.0000 | 3.86 s | 0.91 s |
| screw | 20 | 1.07e-6 | 1.0000 | 26.9 s | 1.84 s |

### 4.3 论文-代码差异核对
`docs/01` §4 的 Q1-Q18 已逐条核对（多数为读码核对，部分经对拍实测），新增：Q19（`iaa.Invert()` 默认 p=0，恒等）、Q20（`faiss_on_cpu` 分支缺 `index` 定义）、Q21（torch.hub 与 HF 的 DINOv2 位置编码插值偏移不同）、Q22（imgaug 与 numpy 2 不兼容）。Q15 的"单位范数"表述经实测更正：官方语义原型是单位向量的均值，范数 0.80-0.97。

## 5. 与论文的对比与分析
本阶段不产出可与论文对比的全量指标，对比在阶段 3 进行。

## 6. 问题与解决
| 问题 | 根因 | 解决方式 | 是否影响结果 |
|---|---|---|---|
| 官方 `.cuda()`/faiss GPU 硬编码 | 官方只支持 GPU | 逐处替换为 `device`；CPU 上建 IVF | 否 |
| CPU 上引导特征被改写 | `from_numpy`/`.float()`/`.to('cpu')` 不拷贝（Q15） | `.clone()` | 是（不修则算法变了） |
| `faiss_on_cpu` 分支崩溃 | 官方未定义 `index`（Q20） | 统一建 IVF | 否 |
| imgaug 与 numpy 2 不兼容 | `np.sctypes` 被移除 | `aug_compat.py` | 可能轻微（增强实现近似） |
| DTD 路径不存在 | 官方读后覆盖（Q4） | 删除读取 | 否（原本就未使用） |
| faiss CPU 检索过慢 | 逐向量扫描 + 大 k | `TorchIVF`（§4.2） | 否（等价，已实测） |

## 7. 验收结论
- [x] 官方代码固定在 commit `e9d766e`，补丁为原地修改并由 `CPU_PATCH_NOTES.md` 逐条记录。
- [x] 冒烟测试跑通并输出指标，断点续训可用，完整评测脚本可用且数值与训练内评测一致。
- [x] 论文-代码差异清单已核对，新增发现已补充。

## 8. 返工记录
无。

## 9. 下一步
进入阶段 2 的收尾（对拍与覆盖率）与阶段 3 的独立实现全量训练。
