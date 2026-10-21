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
