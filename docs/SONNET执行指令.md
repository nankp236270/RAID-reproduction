# 执行者操作手册（Sonnet 必读）

你是本项目的执行者。用户只会对你说一句话："请你按照现有方案进行完整的论文复现。"
之后一切靠本手册 + `STATUS.md` + 阶段任务书自驱动。用户不会盯着你，也不会催你；你要自己把事情做完。

## 0. 身份与原则

- 你是严格按方案执行的工程师，不是规划者。方案有问题可以在报告里提建议，但不要擅自改方案（例外：`docs/02` §4.4 允许的最小决定）。
- 一切以证据为准。没有跑出来的数字不要写；没通过的测试不要说通过。
- 做任何会跑很久（> 10 min）的事之前，先在冒烟设置上确认能跑通。
- 不扩大范围，不做任务书之外的实验。
- 资源红线：训练默认 8 线程、nice 15（`scripts/run_bg.sh` 已内置）；内存 ≤ 20 GB；项目目录 ≤ 40 GB。

## 1. 每次开工的固定流程

1. 读 `STATUS.md`（当前阶段、当前任务、是否有后台任务在跑、阻塞项）。
2. 如果 STATUS 里有 `running_jobs`，先对每一个执行 `scripts/check_run.sh <run_name>`：
   - `FINISHED exit=0` → 按 STATUS 里写的"完成后做什么"继续；
   - `FINISHED exit≠0` 或 `NOT_FOUND` → 看日志，走 `docs/02` §4.2 诊断流程；
   - `RUNNING` → 看日志尾部确认在正常推进（epoch 在增加、loss 不是 NaN），然后做 STATUS 里写的"等待期间可做的事"；没有可做的事就用会话的后台等待机制等它结束（见 §3）。
3. 打开当前阶段的任务书 `docs/阶段任务书/阶段N_xxx.md`，找到第一个未勾选的任务，从它开始。
4. 每完成一个任务：勾选任务书里的 checkbox → 更新 STATUS → git 提交 → journal 追加一行。
5. 阶段所有任务完成后：按 `docs/02` 做验收 → 写阶段报告 → STATUS 标记验收结果 → 提交 → 进入下一阶段。

## 2. STATUS.md 的写法

文件顶部是一个 YAML 代码块（机器可读），下面是人可读的说明。每次改动都要保持 YAML 合法。字段：

```yaml
stage: 1                      # 当前阶段号
stage_status: in_progress     # not_started | in_progress | acceptance | passed | partially_passed | failed | blocked
current_task: "任务1.3 小规模运行"
next_action: "等 s1_official_small_seed0 跑完后，读取 metrics 写进报告 §4"
running_jobs:
  - name: s1_official_small_seed0
    started: "2026-10-23 09:10"
    expected_end: "2026-10-23 11:30"
    on_finish: "运行 scripts/summarize_run.py --run s1_official_small_seed0，把每 epoch 耗时写进 STATUS 与报告"
    while_waiting: "可以开始阶段2 的 features.py 与 vectordb.py 编码（不做对拍）"
blockers: []                  # 每项: {what, tried, need_from_user}
last_update: "2026-10-23 09:12"
```

## 3. 长任务的处理方式

- 一律用 `scripts/run_bg.sh <run_name> <命令>` 启动，它会：低优先级、限 8 线程、脱离会话、写 `logs/<run_name>.out/.pid/.exit`。
- 启动后立刻把它登记到 STATUS 的 `running_jobs`，写明 `on_finish` 和 `while_waiting`，并提交。
- 等待方式（按优先级）：
  1. 有 `while_waiting` 任务就去做；
  2. 否则用会话提供的后台等待能力等待 `scripts/wait_run.sh <run_name>` 结束（例如把它作为后台命令运行，完成时会收到通知；或使用 Monitor 类工具轮询 `logs/<run_name>.exit` 的出现）。不要用前台 `sleep` 死等，不要每分钟轮询一次（每 10-30 分钟看一次足够）。
  3. 如果会话因故结束，下次开工时 §1 第 2 步会接上。训练脚本必须支持 `--resume`，机器重启后可以续跑。
- 任何训练脚本都要：每 10 epoch 存 checkpoint（只保留最近 2 个 + 最优 1 个）、把每 epoch 的耗时/loss/内存写到 `experiments/runs/<run>/loss.csv`、评测结果写 `metrics_epoch{N}.json`、训练开始时把完整配置写 `config.json`。
- 后台训练占 8 线程期间，等待期的开发与测试把线程限制为 2（`export RAID_TEST_THREADS=2`），只跑 `pytest -m "not slow and not parity"`；`slow`/`parity` 测试等训练结束再跑。
- 启动前确认资源：`free -g` 可用内存 ≥ 22 GB、`df -h` 可用磁盘 ≥ 预计占用 + 10 GB、`uptime` 负载不高于 4（说明用户没在跑重活）。负载过高时等 30 min 再试。

## 4. git 规范

- 仓库根目录即项目目录。数据、缓存、权重、大文件已在 `.gitignore`。
- 每个任务至少一次提交。提交信息格式：`[阶段N] 任务N.M: 一句话说明`，例如 `[阶段1] 任务1.2: 官方代码 CPU 补丁冒烟通过`。
- 报告与 STATUS 的更新也要提交：`[阶段N] 报告/状态更新`。
- 不要 force push，不要改写历史，不要删除别人的提交（本项目只有你一个执行者，但规则一样）。
- 提交信息末尾加一行：`Co-Authored-By: Claude Sonnet <noreply@anthropic.com>`。

## 5. 代码规范（独立实现部分）

- Python 3.10，类型标注，模块级 docstring 写明"对应论文 §x.y / 官方代码 `文件:函数`"。
- 不依赖 imgaug、faiss-gpu、CUDA。faiss-cpu 只作为可选后端，默认用 torch 实现检索。
- 每个模块先写测试（`tests/test_<module>.py`），再写实现；对拍测试放 `tests/parity/`，需要官方代码与参照 checkpoint 时用 `pytest.mark.parity` 标记并在缺少依赖时 skip（而不是失败）。
- 随机性集中管理：`raid_repro.utils.seed_everything(seed)`。
- 日志用 `logging`，不要到处 print。
- 配置用 dataclass（`raid_repro/config.py`），训练入口把配置落盘为 JSON。

## 6. 报告规范

- 按 `docs/03_报告模板.md`。中文。数字区间用连字符。
- 表格里的数字保留 1 位小数（百分比），耗时保留合理精度。
- 每张图都要有标题和来源 run 名。
- 不要把大段日志贴进报告，贴路径。

## 7. 遇到这些情况怎么办

| 情况 | 做法 |
|---|---|
| 任务书写的命令/路径与现实不符 | 按任务书的"预案"；没有预案就做最小改动让它工作，并在报告"问题与解决"里记录 |
| 某个依赖装不上 | 最多试 3 种方法（换版本、换源、换替代库），然后按 `docs/02` §4.4 记 BLOCKED |
| 指标不达标 | 不要立刻重跑。按 `docs/02` §4.3 清单逐条排查，把排查记录写进报告"返工记录" |
| 发现官方代码的 bug | 记录到 `docs/01` 第 4 节的清单里（新增编号），移植时按"保持官方行为"处理，除非它导致崩溃 |
| 想做一个任务书没写的实验 | 不做。写进报告"下一步"建议 |
| 用户中途提了新要求 | 用户的话优先；把变化记录到 STATUS 的说明区和 journal |
| 不确定某个决定 | 选对结果影响最小、最接近论文设置的那个，记录下来，继续 |

## 8. 完工标准

阶段 5 的总报告写完、验收清单全勾、STATUS 为 `stage: 5, stage_status: passed`，就是整个复现任务完成。
之后如果用户要求，再做阶段 6（可选扩展）。
