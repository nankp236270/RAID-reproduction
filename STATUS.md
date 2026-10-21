# 项目进度状态

```yaml
stage: 1
stage_status: in_progress
current_task: "任务1.4 小规模运行"
next_action: "等 s1_official_small_seed0(约14:15) 与 s3_cache(约12:30) 结束；之后 build_db，再启动 s1_official_full_seed0。阶段2/3/4 代码已就绪(2.8 报告与阶段3.6 待做)"
running_jobs:
  - name: s1_official_small_seed0
    started: "2026-10-21 08:29"
    expected_end: "2026-10-21 14:15"
    on_finish: "任务1.4步骤2-4：scripts/check_run.sh 确认 exit=0；用 loss.csv 的 seconds 中位数外推全量耗时(×3629/864×100+评测)；检查 e=30/35/40 的 metrics；写进 STATUS 与报告；提交"
    while_waiting: "阶段2 任务2.8 与阶段3/4 代码(2线程)。注意：08:29 起我的测试与 s3_cache 同时在跑，本运行每 epoch 耗时(loss.csv seconds)偏高，不能直接外推全量耗时；以基准 45.4h 与全量运行实测为准"
  - name: s3_cache
    started: "2026-10-21 09:08"
    expected_end: "2026-10-21 12:30"
    on_finish: "python -m raid_repro.pipeline.build_db --cache cache/mvtec --out cache/mvtec/db_seed0 --n_templates 80 --seed 0 --train_cost (2线程跑), 核对 train_index 14516/template 3629/test 1725, du -sh cache/mvtec 写进报告"
    while_waiting: "仅 2 线程；等待 s1_official_small_seed0 结束，再启动 s1_official_full_seed0"
blockers: []
last_update: "2026-10-21 08:35"
```

## 说明

- 2026-10-21：规划完成，等待执行者开始阶段 0。
- 2026-10-21：任务0.1完成。系统 python 无 python3-venv/ensurepip，改用 `uv venv --system-site-packages .venv`，安装一律用 `uv pip install`（venv 内无 pip）。imgaug 0.4.0 在 numpy 2.2.6 下 import 即失败（np.sctypes 已移除），按预案不降级 numpy，阶段1任务1.2 用 opencv/PIL 实现 aug_compat。
- 2026-10-21：huggingface_hub.snapshot_download 反复卡死(0% CPU、同一批文件)，改写 scripts/download_mvtec.py 为 tree API + urllib 线程池(可补缺)。
- 2026-10-21：任务0.3结论：torch.hub(interpolate_offset=0.1) 与 HF 的 patch 特征不等价(448输入 min cos 0.667/mean 0.9988)；把 hub.interpolate_offset 设为 0 后与 HF 完全一致(min 0.9999996)。官方用 hub 默认值，故独立实现以 hub 为准，HF 路径需复现 offset=0.1 的位置编码插值。
- 2026-10-21：任务0.4基准完成：官方全量 100 epoch 外推 ≈45.4 h(<48 h，不触发预案)，见 experiments/benchmarks/cpu_benchmark.json。
- 2026-10-21：阶段1任务1.1-1.3完成。官方代码补丁见 official/CPU_PATCH_NOTES.md；冒烟(bottle+toothbrush,3 epoch)约 6 min、峰值 RSS≈2.1 GB(bs8)，resume 与 eval_full 验证通过，eval_full 数值与训练内评测一致。
- 2026-10-21：阶段2 任务2.0-2.7 完成(代码+单元测试+对拍，用冒烟产物验证；全量基线产物到位后需重跑 test_parity_moe/test_parity_end2end/test_parity_retrieval/test_parity_metrics)。发现 docs/01 Q15 "语义原型单位范数"不实：官方 IVF 中心范数 0.80-0.97，独立实现原样使用。
- 2026-10-21 09:30：补写文档——reports/阶段1_官方代码基线报告.md(草稿)、reports/阶段2_核心模块复现报告.md(草稿)、docs/执行偏离记录.md；docs/01 加核对列并新增 Q19-Q22；任务书已完成项勾选。待补：阶段2 完整覆盖率(含slow，需等训练空档)；全量基线产物到位后重跑 4 个对拍文件。
- 各阶段验收结果（执行者填写）：

| 阶段 | 结果 | 日期 | 报告 |
|---|---|---|---|
| 0 | 通过 | 2026-10-21 | reports/阶段0_环境与数据准备报告.md |
| 1 | - | - | - |
| 2 | - | - | - |
| 3 | - | - | - |
| 4 | - | - | - |
| 5 | - | - | - |
