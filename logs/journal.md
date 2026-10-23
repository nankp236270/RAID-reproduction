# 执行日志（追加式，不要删改历史）

格式：`- YYYY-MM-DD HH:MM | 阶段X | 事件 | 备注`

- 2026-10-21 | 规划 | Fable 完成复现方案制定，仓库初始化 | 等待 Sonnet 从阶段 0 开始执行
- 2026-10-21 08:00 | 阶段0 | 任务0.1完成 | uv venv 代替 python -m venv；imgaug 与 numpy2 不兼容(np.sctypes)，走 aug_compat 预案
- 2026-10-21 08:00 | 阶段0 | 任务0.3/0.4 完成，下载器重写 | hub vs HF 差异=interpolate_offset；官方100ep≈45h
- 2026-10-21 08:20 | 阶段0 | 数据校验通过，报告写完，验收通过 | 进入阶段1
- 2026-10-21 08:35 | 阶段1 | 任务1.1-1.3完成 | 官方代码CPU补丁+冒烟/续训/eval_full 通过
- 2026-10-21 09:10 | 阶段1-4 | 阶段2模块全部完成并对拍; 阶段3/4代码就绪; 启动 s3_cache(2线程) | small run 与 cache 并行
- 2026-10-21 09:30 | 文档 | 补写阶段1/2 报告草稿、执行偏离记录、docs/01 核对列 | 等待 s1_official_small_seed0 与 s3_cache
- 2026-10-21 09:41 | 阶段1 | 停止 1.4 小规模运行，启动 1.5 官方全量基线 s1_official_full_seed0 | 用户授权合理裁量
- 2026-10-21 10:14 | 阶段1 | faiss CPU 检索过慢→TorchIVF 替换并重启全量基线; 新增 watchdog | 见 CPU_PATCH_NOTES
- 2026-10-21 12:20 | 阶段3 | 缓存完成; 启动 build_db(含train_cost) | 官方全量基线 epoch3 完成
- 2026-10-21 12:58 | 阶段3 | 建库完成; 启动 s3_repro_full_seed0 | 与官方基线并行
- 2026-10-21 14:25 | 阶段3 | 范围调整为"独立实现为主体、官方代码仅作对拍参照"; 独立实现训练改 10 线程重启(2.9 s/步) | 文档同步修订

## 2026-10-22 阶段 3 完成
- s3_repro_full_seed0 训练结束（19.6 h，RSS 峰值 7.8 GB）。epoch 100 完整评测：I-AUROC 98.6、P-AUROC 97.7、P-AP 67.4（论文 99.4 / 98.6 / 71.7），主指标差距 0.8 / 0.9，判定通过。
- best（epoch 40）参考：99.1 / 98.3 / 67.9。指标 epoch 30-60 最好，之后缓慢下降，原因未验证。
- 未单独运行 3.3 的冒烟与测速，已在报告如实记录。报告：reports/阶段3_端到端复现报告.md。

## 2026-10-23 阶段 4 完成
- ID0 98.85/97.70/58.5；ID6 99.05/98.55/68.7；ID4 99.00/98.45/68.9；ID7(e50) 98.96/98.37/67.9（I-AUROC/P-AUROC/P-AP）。Table 6 趋势仅 ID0<ID7 成立。
- 模板数 20/40/80：98.4/98.3/98.6（I-AUROC）；分层 vs 平铺：单图检索 0.048 s vs 0.350 s，精度差 0.1；去掉 + min_k C：I-AUROC -1.6、P-AUROC -2.6、P-AP -9.8；k_sem=20 无变化。
- ID6 训练结束后我约 10 小时没有及时推进后续实验。ID2（可选）未做。

## 2026-10-23 阶段 5 完成
- 写 reports/总报告_RAID复现.md、scripts/check_report_links.py（三份报告路径检查通过）、scripts/make_method_figure.py；README 填入结果速览与复现入口。
- 清理：删除主运行 epoch90.pth/last.pth；保留 epoch50/epoch100/best。s1_official_smoke_seed0 保留（对拍测试依赖）。

## 2026-10-23 补跑阶段 3 的冒烟与测速
- s3_repro_smoke：e=3 I-AUROC 99.6 / P-AUROC 99.4，约 49 s/epoch。s3_repro_speed：154 s/epoch(2.85 s/步)，外推全量约 18.0 h，实际 19.6 h。均晚于全量训练运行，已在阶段 3 报告 §2 如实记录。
