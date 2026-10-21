# 项目进度状态

```yaml
stage: 3
stage_status: in_progress
current_task: "任务3.3 独立实现全量训练（进行中）"
next_action: "等 s3_repro_full_seed0 跑完(约 10-22 上午)；中途在 e=30/40 检查评测指标；结束后运行任务3.4 完整评测、3.5 出图、3.6 对比与阶段3报告"
running_jobs:
  - name: s3_repro_full_seed0
    started: "2026-10-21 14:25"
    expected_end: "2026-10-22 11:00"
    on_finish: "任务3.4：python -m raid_repro.pipeline.evaluate --run experiments/runs/s3_repro_full_seed0 --ckpt epoch100 --save_maps (及 --ckpt best 另列)；3.5 出图；3.6 与论文对比及阶段3报告；随后阶段4 消融(串行)"
    while_waiting: "补测阶段2完整覆盖率(2线程)；写阶段3/4/5 报告草稿；准备阶段4 消融脚本"
blockers: []
last_update: "2026-10-21 14:55"
```

## 说明

- 范围：以独立实现为主体，结果与论文数字对比；官方代码（CPU 移植版）作为逐模块数值对拍的参照实现，不做全量训练。
- 2026-10-21：阶段 0 验收通过；阶段 1（参照实现 CPU 移植）完成，报告见 reports/阶段1_参照实现CPU移植报告.md；阶段 2 模块、单元测试与对拍完成，报告草稿待补完整覆盖率；阶段 3/4 的管线与消融开关代码已就绪并有测试。
- 特征缓存（cache/mvtec，15G）与向量库（cache/mvtec/db_seed0，含训练检索代价体）已建好。
- 独立实现训练：10 线程，实测 2.9 s/步（≈11 min/epoch）。
- 看门狗：scripts/watchdog.sh 对 s3_repro_full_seed0 常驻（进程消失/日志停滞/NaN/内存/磁盘/耗时变慢时通知）。

| 阶段 | 结果 | 日期 | 报告 |
|---|---|---|---|
| 0 | 通过 | 2026-10-21 | reports/阶段0_环境与数据准备报告.md |
| 1 | 通过 | 2026-10-21 | reports/阶段1_参照实现CPU移植报告.md |
| 2 | 待定（覆盖率） | - | reports/阶段2_核心模块复现报告.md |
| 3 | - | - | - |
| 4 | - | - | - |
| 5 | - | - | - |
