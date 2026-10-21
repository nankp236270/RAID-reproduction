# 项目进度状态

```yaml
stage: 1
stage_status: in_progress
current_task: "任务1.5 全量基线训练(进行中)"
next_action: "等 s1_official_full_seed0 与 s3_cache；缓存完成后 build_db 并启动独立实现全量训练"
running_jobs:
  - name: s1_official_full_seed0
    started: "2026-10-21 10:14"
    expected_end: "2026-10-24 22:00"
    on_finish: "任务1.6：eval_full_mvtec.py 出 7 项指标与 maps；随后重跑 4 个对拍文件、补测含slow覆盖率；写阶段1终稿报告并验收"
    while_waiting: "s3_cache 完成后：build_db --train_cost(2线程)，启动 s3_repro_full_seed0 (RAID_THREADS=4)；写阶段3/4 脚本与报告草稿"
  - name: s3_repro_full_seed0
    started: "2026-10-21 12:58"
    expected_end: "2026-10-23 07:00"
    on_finish: "任务3.4：python -m raid_repro.pipeline.evaluate --run experiments/runs/s3_repro_full_seed0 --ckpt epoch100 --save_maps (及 --ckpt best 另列)；3.5 出图；3.6 三方对比与阶段3报告"
    while_waiting: "写阶段3/4 报告草稿；官方基线结束后重跑对拍"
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
- 2026-10-21 09:41：用户授权"只要复现产物+阶段报告+结果报告，其余合理裁量"。裁量：停掉官方小规模运行(1.4，跑了7 epoch，未到评测点)，直接启动官方全量基线；全量运行在 e=30/40 的评测与实测每 epoch 耗时代替 1.4 的作用。小规模运行产物保留但不作为结论。
- 2026-10-21 10:14：首次启动的全量基线实测 28 s/步(外推>7天)，定位为 faiss CPU IVF 检索慢(基准低估)；官方补丁改用等价 TorchIVF(距离差≤1.13e-6、Jaccard 1.0)，重启 s1_official_full_seed0。看门狗：scripts/watchdog.sh 已对 s1_official_full_seed0 与 s3_cache 常驻(异常时会通知)。
- 2026-10-21 10:30：TorchIVF 版实测 9 s/步(≈34 min/epoch，缓存任务并行时)，100 epoch+8 次评测≈61 h，预计 10-23 23:00 结束；step20/40 的 loss 与旧 faiss 版逐位相同。
- 2026-10-21 12:16：s3_cache 完成(train 14516/template 3629/test 1725，空mask 0，15G)。
- 2026-10-21 12:58：s3_build_db 完成(14516行代价体, 4.9G)，启动独立实现全量训练 s3_repro_full_seed0 (4线程, 与官方基线并行)。
- 2026-10-21 13:05：独立实现训练实测 6.4 s/步(≈24 min/epoch，4线程，100 epoch+8次评测≈42 h，预计 10-23 07:00)；两训练并行使官方基线从≈35 min/epoch 变为≈37 min/epoch，官方预计 10-24 夜(独立实现结束后会回到≈34 min/epoch)。
- 各阶段验收结果（执行者填写）：

| 阶段 | 结果 | 日期 | 报告 |
|---|---|---|---|
| 0 | 通过 | 2026-10-21 | reports/阶段0_环境与数据准备报告.md |
| 1 | - | - | - |
| 2 | - | - | - |
| 3 | - | - | - |
| 4 | - | - | - |
| 5 | - | - | - |
