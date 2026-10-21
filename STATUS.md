# 项目进度状态

```yaml
stage: 0
stage_status: in_progress
current_task: "任务0.2 下载并校验 MVTec-AD"
next_action: "等 s0_download_mvtec4 结束 -> 校验数据 -> 写阶段0报告"
running_jobs:
  - name: s0_download_mvtec4
    started: "2026-10-21 07:47"
    expected_end: "2026-10-21 08:30"
    on_finish: "rm -rf data/mvtec_ad/.cache; python scripts/verify_mvtec.py 期望 ALL CHECKS PASSED；然后任务0.2收尾提交"
    while_waiting: "任务0.3/0.4 已做完，仅剩写阶段0报告草稿（reports/阶段0_...）"
blockers: []
last_update: "2026-10-21 08:00"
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
| 0 | - | - | - |
| 1 | - | - | - |
| 2 | - | - | - |
| 3 | - | - | - |
| 4 | - | - | - |
| 5 | - | - | - |
