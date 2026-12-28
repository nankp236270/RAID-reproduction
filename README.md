# RAID 论文复现项目

复现 CVPR 2026 论文 **RAID: Retrieval-Augmented Anomaly Detection**（Cai 等，东北大学 / Surrey）提出的无监督异常检测框架。
主线目标：在 MVTec-AD 全量多类设置下，独立实现 RAID 的核心模块（以官方代码的 CPU 移植版作为数值对拍的参照实现），端到端训练并与论文数字对比，附消融。
全部在一台 **无 GPU** 的 12 核 / 32 GB 机器上完成。

- 论文：https://arxiv.org/abs/2602.19611
- 官方代码：https://github.com/Mingxiu-Cai/RAID （固定 commit `e9d766e`）

### 论文和官方代码

论文原文和官方代码归原作者所有，不随本仓库分发。文档里提到的 `paper/` 和 `official/RAID/` 两个目录要自己准备：

- `paper/`：从 arXiv 下载论文 PDF，存为 `paper/RAID_CVPR2026.pdf`。
- `official/RAID/`：官方代码的 CPU 移植版，用作数值对拍的参照实现。还原办法：

  ```bash
  git clone https://github.com/Mingxiu-Cai/RAID official/RAID
  git -C official/RAID checkout e9d766eba0c994291b313b9d3678bcf44367b1e5
  rm -rf official/RAID/.git
  git apply official/cpu_port.patch      # 本项目为在 CPU 上运行所做的改动，说明见 official/CPU_PATCH_NOTES.md
  ```

依赖官方代码的对拍测试在没有 `official/RAID/` 时无法运行；独立实现（`src/`）不依赖它。
- 规划者：Claude Fable 5.1；执行者：Claude Sonnet

## 怎么启动执行者

对 Sonnet 说一句：**"请你按照现有方案进行完整的论文复现。"**
它会读 `docs/SONNET执行指令.md` 和 `STATUS.md`，从当前阶段的第一个未完成任务继续，直到阶段 5 完成。
长时间训练会脱离会话在后台运行（`scripts/run_bg.sh`），会话中断后再说同一句话即可接续。

查看进度：`cat STATUS.md`；查看后台任务：`scripts/check_run.sh <run_name>`；事件流水：`logs/journal.md`。

## 目录

| 路径 | 内容 |
|---|---|
| `docs/00_复现总方案.md` | 总方案：目标、取舍、阶段、资源约束、风险 |
| `docs/01_论文精读与代码解读.md` | 方法细节、超参、论文-代码差异清单、目标数字 |
| `docs/02_验收标准与返工规则.md` | 每阶段验收清单、数值阈值、失败处理流程 |
| `docs/03_报告模板.md` | 阶段报告固定结构 |
| `docs/SONNET执行指令.md` | 执行者操作手册 |
| `docs/阶段任务书/` | 阶段 0-6 的逐步任务（checkbox） |
| `STATUS.md` | 当前进度（机器可读 YAML + 说明） |
| `reports/` | 阶段报告与总报告（汇报取材处），`reports/figures/` 为图 |
| `official/RAID/` | 官方代码 + CPU 补丁（`official/CPU_PATCH_NOTES.md`） |
| `src/raid_repro/` | 独立实现 |
| `tests/` | 单元测试与对拍测试 |
| `scripts/` | 后台运行/检查/等待脚本，数据下载与校验脚本 |
| `experiments/runs/<run>/` | 每次运行的配置、日志、指标、checkpoint |
| `data/`、`cache/` | 数据集与特征缓存（git 忽略） |
| `logs/` | 后台任务输出与事件日志 |

## 阶段一览

| 阶段 | 内容 | 报告 |
|---|---|---|
| 0 | 环境、数据、性能基准 | `reports/阶段0_环境与数据准备报告.md` |
| 1 | 参照实现（官方代码）CPU 移植 | `reports/阶段1_参照实现CPU移植报告.md` |
| 2 | 核心模块独立实现与对拍 | `reports/阶段2_核心模块复现报告.md` |
| 3 | 独立实现端到端训练与评测 | `reports/阶段3_端到端复现报告.md` |
| 4 | 消融与分析 | `reports/阶段4_消融与分析报告.md` |
| 5 | 总报告 | `reports/总报告_RAID复现.md` |
| 6（可选） | VisA / 少样本 | - |

## 结果速览

MVTec-AD 15 类均值（%），独立实现 epoch 100，单 seed：

| 指标 | 论文 RAID | 独立实现 | 差距 |
|---|---|---|---|
| I-AUROC（主） | 99.4 | 98.6 | -0.8 |
| P-AUROC（主） | 98.6 | 97.7 | -0.9 |
| I-AP | 99.8 | 99.3 | -0.5 |
| I-F1max | 98.7 | 97.5 | -1.2 |
| P-AP | 71.7 | 67.4 | -4.3 |
| P-F1max | 68.5 | 65.8 | -2.7 |
| AUPRO | 95.6 | 93.5 | -2.1 |

两项主指标差距均 ≤ 1.0，判定通过；消融中 MoE 各组件对 AUROC 的作用未复现，详见 `reports/总报告_RAID复现.md`。

## 如何复现本项目结果

完整命令清单见 `reports/总报告_RAID复现.md` 第 8 节。环境：`uv venv --system-site-packages .venv`，依赖见 `docs/环境/requirements_lock.txt`；全量训练在 12 核 CPU 上约 20 小时。
