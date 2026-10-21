# 项目进度状态

```yaml
stage: 1
stage_status: not_started
current_task: "任务1.1 固定版本克隆官方代码"
next_action: "按 docs/阶段任务书/阶段1_官方代码CPU移植与基线.md 从任务 1.1 开始"
running_jobs: []
blockers: []
last_update: "2026-10-21 08:20"
```

## 说明

- 2026-10-21：规划完成，等待执行者开始阶段 0。
- 2026-10-21：任务0.1完成。系统 python 无 python3-venv/ensurepip，改用 `uv venv --system-site-packages .venv`，安装一律用 `uv pip install`（venv 内无 pip）。imgaug 0.4.0 在 numpy 2.2.6 下 import 即失败（np.sctypes 已移除），按预案不降级 numpy，阶段1任务1.2 用 opencv/PIL 实现 aug_compat。
- 2026-10-21：huggingface_hub.snapshot_download 反复卡死(0% CPU、同一批文件)，改写 scripts/download_mvtec.py 为 tree API + urllib 线程池(可补缺)。
- 2026-10-21：任务0.3结论：torch.hub(interpolate_offset=0.1) 与 HF 的 patch 特征不等价(448输入 min cos 0.667/mean 0.9988)；把 hub.interpolate_offset 设为 0 后与 HF 完全一致(min 0.9999996)。官方用 hub 默认值，故独立实现以 hub 为准，HF 路径需复现 offset=0.1 的位置编码插值。
- 2026-10-21：任务0.4基准完成：官方全量 100 epoch 外推 ≈45.4 h(<48 h，不触发预案)，见 experiments/benchmarks/cpu_benchmark.json。
- 各阶段验收结果（执行者填写）：

| 阶段 | 结果 | 日期 | 报告 |
|---|---|---|---|
| 0 | 通过 | 2026-10-21 | reports/阶段0_环境与数据准备报告.md |
| 1 | - | - | - |
| 2 | - | - | - |
| 3 | - | - | - |
| 4 | - | - | - |
| 5 | - | - | - |
