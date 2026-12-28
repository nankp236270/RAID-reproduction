# 项目进度状态

```yaml
stage: 5
stage_status: passed
current_task: "阶段5 总报告与收尾完成"
next_action: "主线完成。可选阶段 6 等待用户指示"
running_jobs: []
blockers: []
last_update: "2026-10-23 07:00"
```

## 说明

- 范围：以独立实现为主体，结果与论文数字对比；官方代码（CPU 移植版）作为逐模块数值对拍的参照实现，不做全量训练。
- 2026-10-21：阶段 0 验收通过；阶段 1（参照实现 CPU 移植）完成，报告见 reports/阶段1_参照实现CPU移植报告.md；阶段 2 验收通过（80 用例全过，覆盖率 90%）；阶段 3/4 的管线与消融开关代码已就绪并有测试。
- 特征缓存（cache/mvtec，15G）与向量库（cache/mvtec/db_seed0，含训练检索代价体）已建好。
- 独立实现训练：10 线程，实测 2.9 s/步（≈11 min/epoch）。
- 看门狗：scripts/watchdog.sh 对 s3_repro_full_seed0 常驻（进程消失/日志停滞/NaN/内存/磁盘/耗时变慢时通知）。

| 阶段 | 结果 | 日期 | 报告 |
|---|---|---|---|
| 0 | 通过 | 2026-10-21 | reports/阶段0_环境与数据准备报告.md |
| 1 | 通过 | 2026-10-21 | reports/阶段1_参照实现CPU移植报告.md |
| 2 | 通过 | 2026-10-21 | reports/阶段2_核心模块复现报告.md |
| 3 | 通过 | 2026-10-22 | reports/阶段3_端到端复现报告.md |
| 4 | 部分通过(Table6 趋势仅 1/3 成立；分层检索、模板数、Q6 成立) | 2026-10-23 | reports/阶段4_消融与分析报告.md |
| 5 | 通过 | 2026-10-23 | reports/总报告_RAID复现.md |
- 2026-12-28：为腾磁盘空间，删除了原始数据集 `data/mvtec_ad`（5 GB，公开数据集，可用 `scripts/download_mvtec.py` 重新下载）和特征缓存 `cache/mvtec`（23 GB，可由数据集重新计算）。训练出的模型 `experiments/runs/` 保留在本地（不进 git）。代码和报告已推到 GitHub 私有仓库 `nankp236270/RAID-paper-reproduction`。
