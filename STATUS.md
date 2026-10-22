# 项目进度状态

```yaml
stage: 3
stage_status: passed
current_task: "阶段4：ID0 已评测(s4_ablate_retrieval_only)，ID4 训练进行中"
next_action: "阶段4 串行：ID4(--ablation id4_no_moe_g, 50ep) 再 ID6 训练；推理类实验(ID0/模板数/平铺/no_add_min_cost)不得与训练并行"
running_jobs:
  - name: s4_ablate_id4_seed0
    started: "2026-10-22 11:03"
    expected_end: "2026-10-22 15:00（按 1 s/步初估，待核实）"
    on_finish: "evaluate --ckpt epoch50 (若 quick_eval 已给出 metrics_epoch50.json 则据此)；随后启动 s4_ablate_id6_seed0 (--ablation id6_no_moe_g_no_router_c)，串行"
    while_waiting: "写阶段4报告草稿；不得并行跑推理或测试"
blockers: []
last_update: "2026-10-22 11:30"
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
| 4 | - | - | - |
| 5 | - | - | - |
