# 阶段 1：官方代码 CPU 移植与基线

> 目标：让官方代码在本机 CPU 上以论文设置完整跑完 MVTec-AD 全量多类训练，得到可信的基线数字（L1），并核对论文与代码的差异。
> 时间盒：3 天（训练本身约 30-36 h）。验收清单：`docs/02` §3 阶段 1。
> 产物：`official/RAID/`（固定 commit + CPU 补丁）、`official/CPU_PATCH_NOTES.md`、三级运行结果 `experiments/runs/s1_official_{smoke,small,full}_seed0/`、`reports/阶段1_官方代码基线报告.md`。

官方代码用相对导入（`from src.moe1 import ...`），运行时需要 `PYTHONPATH=official/RAID/RAID`。下文所有命令都带这个前缀。

---

## 任务 1.1：固定版本克隆官方代码

- [x] **步骤 1**：
  ```bash
  git clone https://github.com/Mingxiu-Cai/RAID.git official/RAID
  git -C official/RAID checkout e9d766eba0c994291b313b9d3678bcf44367b1e5
  git -C official/RAID rev-parse HEAD > official/OFFICIAL_COMMIT.txt
  rm -rf official/RAID/.git
  find official/RAID -name __pycache__ -type d -exec rm -rf {} +
  ```
  说明：删除嵌套 `.git`，让外层仓库直接跟踪官方文件；这样后续补丁可以用外层 `git diff` 查看。
- [x] **步骤 2**：提交原始版本（这是"补丁前"的基准点，记下这次提交的 hash 写进 `official/OFFICIAL_COMMIT.txt` 第二行，格式 `pristine_commit: <hash>`）：
  `git add official && git commit -m "[阶段1] 任务1.1: 官方代码原始版本 e9d766e"`

## 任务 1.2：CPU 移植补丁

原则：**只改设备、路径、依赖兼容、评测频率、日志与断点续训；不改算法与超参**。每处改动在 `official/CPU_PATCH_NOTES.md` 里列一条（文件、行、改了什么、为什么）。

- [x] **步骤 1**：`official/RAID/RAID/run_train_mvtec.py`
  - 删除 `os.environ["CUDA_VISIBLE_DEVICES"]`；`--device` 默认 `cpu`；`get_model(..., 'cuda', ...)` 改为 `args.device`。
  - **epoch 约定**：循环变量 `epoch` 保持官方的 0 起算并原样传给 `net(..., epoch)`（这样 `dense_warmup_epochs=30` 仍是前 30 个 epoch 稠密，与官方一致）；日志与文件名用已完成 epoch 数 `e = epoch + 1`（1 起算）；评测条件：`e >= eval_start and (e % eval_every == 0 or e == epochs)`（默认 e = 30,40,...,100 共 8 次；e=30 评的是纯稠密阶段的模型）；checkpoint 文件名 `epoch{e}.pth`。
  - **必须修复 CPU 别名 bug**（`docs/01` Q15）：`feature_guidence = torch.from_numpy(features2).float().clone()`（训练与测试两处），并在 NOTES 中说明这是保持 GPU 语义，不是改算法。
  - 新增参数：`--classes`（逗号分隔，默认全部 15 类）、`--n_templates`（默认 80，保留四类用全量的逻辑）、`--eval_every`（默认 10）、`--eval_start`（默认 30，与官方 `epoch > 30` 语义一致）、`--dense_warmup_epochs`（默认 30，传入模型替代硬编码的 `epoch < 30`）、`--out`（输出目录，默认 `experiments/runs/<tag>`）、`--resume`（从 `<out>/checkpoints/last.pth` 续训）、`--num_workers`（默认 3）、`--threads`（默认 8，调用 `torch.set_num_threads`）。
  - 训练循环：每 epoch 结束写一行到 `<out>/loss.csv`（e、平均 focal loss、平均平衡 loss、耗时秒、RSS MB）；每 10 个 epoch 与最后一个 epoch 存 `<out>/checkpoints/epoch{e}.pth` 与 `last.pth`，字典键固定为 `{'model_state_dict', 'optimizer_state_dict', 'epoch'(已完成数 e), 'rng'(torch/numpy/random 状态)}`，只保留最近 2 个 epoch 文件 + `epoch50.pth`、`epoch100.pth` 永久保留；评测结果写 `<out>/metrics_epoch{N}.json`（分类别 + 均值）。
  - 启动时把 `vars(args)` 写 `<out>/config.json`。
- [x] **步骤 2**：`official/RAID/RAID/src/detection_mvtec.py`
  - `torch.cuda.current_device()`、`.cuda()`、`faiss.StandardGpuResources`、`index_cpu_to_gpu` 全部去掉；`faiss.Kmeans(..., gpu=False)`；索引保持 `IndexIVFFlat(quantizer, d, nlist)` 在 CPU 上 `train/add`。
  - `n_ref_samples` 的模板抽样数改为参数 `n_templates`。
  - 增加 `classes` 参数只处理指定类别。
  - 建库结束后把每类保存到 `<out>/vectordb/<class>.npz`，键：`cls_prototype [384]`、`centroids [50,384]`（`quantizer.reconstruct_n(0, nlist)`）、`tokens [M,384] float16`（已 L2 归一化的全部模板 token，即 `index.add` 的内容）、`list_ids [M] int64`（每个 token 所属倒排表，`quantizer.search(tokens, 1)`）、`template_files`（文件名数组）。约 1 GB，git 忽略。`eval_full_mvtec.py` 与阶段 2 对拍据此**无需重新提特征**即可重建完全相同的索引：`quantizer = IndexFlatL2(d); quantizer.add(centroids); index = IndexIVFFlat(quantizer, d, nlist); index.is_trained = True; index.add(tokens.astype(float32))`。
- [x] **步骤 3**：`official/RAID/RAID/src/moe1.py`
  - `Router.forward` 中 `torch.rand(...).cuda()` 改为 `torch.rand(..., device=x.device)`。
  - `moe_dense_layer2` 的 `epoch < 30` 改为 `epoch < self.dense_warmup_epochs`（构造函数新增该参数，默认 30）。
  - 新增可选参数 `router_noise: bool = True`，为 False 时不加噪声（仅对拍测试用，默认行为不变）。
- [x] **步骤 4**：`official/RAID/RAID/dataset/dataset_multiclass.py`
  - 删除 DTD 相关的 `glob` 与 `cv2.imread`（见 `docs/01` Q4，该结果本来就被覆盖）；`anomaly_source()` 中 `p < 0.5` 分支直接 `anomaly_source_img = aug(image=img)`。
  - `get_data_mutil_class` 只遍历给定的 `classes` 列表（新增构造参数），跳过非目录文件。
  - 若任务 0.1 判定 imgaug 不可用：创建 `official/RAID/RAID/dataset/aug_compat.py`，提供与 10 个增强器同名、同参数范围、`__call__(image=...)` 接口一致的实现（opencv/PIL），`Sequential` 与 `Affine(rotate)` 也要有；数据集文件改为 `try: import imgaug ... except ImportError: from dataset import aug_compat as iaa`。在 NOTES 里逐个说明近似程度。
- [x] **步骤 5**：`official/RAID/RAID/test_eval_mvtec.py`
  - `.cuda()` → `args.device`；`objects` 改为传入的类别列表；`pred_label == "screw"` 的 bug 保持原样（记录 Q3），不修。
  - 像素级指标改为**按类别流式**计算：每类只在内存里保留该类的 map 与 GT。
  - 返回 dict（分类别 + 均值的 I-AUROC、P-AUROC、P-AP），由训练脚本写 JSON。
- [x] **步骤 6**：新建 `official/RAID/RAID/eval_full_mvtec.py`：加载 checkpoint，对指定类别的测试集做推理，产出：
  - `<out>/eval_full/scores.csv`（图像路径、类别、标签、图像级得分）；
  - `<out>/eval_full/maps.npy`（fp16，形状 [N,256,256]，顺序与 scores.csv 一致，这是阶段 3/4 定性对比的素材）；
  - `<out>/eval_full/metrics_full.json`：每类与均值的 7 项指标，I-AUROC/I-AP/I-F1max 用 `post_eval.eval_classification` 的逻辑（sklearn），P-AUROC/P-AP/P-F1max 用 sklearn，AUPRO 用 `post_eval.compute_pro` + `trapezoid(x_max=0.3)/0.3`；
  - `<out>/eval_full/results.md`：Markdown 表。
  评测时固定 `torch.manual_seed(0)`（Router 推理噪声）。
- [x] **步骤 7**：写 `official/CPU_PATCH_NOTES.md`，并用 `git diff <pristine_commit> --stat -- official/RAID` 确认只改了上述文件。
- [x] **步骤 8**：提交：`[阶段1] 任务1.2: 官方代码 CPU 补丁`

## 任务 1.3：冒烟测试

- [x] **步骤 1**：
  ```bash
  PYTHONPATH=official/RAID/RAID scripts/run_bg.sh s1_official_smoke_seed0 \
    python official/RAID/RAID/run_train_mvtec.py --dataset MVTec --data_root data/mvtec_ad --device cpu \
    --classes bottle,toothbrush --n_templates 20 --epochs 3 --eval_every 1 --eval_start 0 --dense_warmup_epochs 2 \
    --bs 8 --num_seeds 1 --preprocess masking_only --faiss_on_cpu --out experiments/runs/s1_official_smoke_seed0
  scripts/wait_run.sh s1_official_smoke_seed0 60
  ```
  期望：退出码 0；总耗时 < 20 min；`metrics_epoch1..3.json` 存在；loss 无 NaN；日志能看到第 3 个 epoch（0 起算 epoch=2）从稠密平均切换到路由（在 `moe_dense_layer2` 切换处打印一次 `router enabled at epoch N`）。
- [x] **步骤 2**：测试断点续训：用 `--resume` 再跑 `--epochs 4`，确认从 epoch 3 继续而不是从 0 开始。
- [x] **步骤 3**：跑 `eval_full_mvtec.py` 对冒烟 checkpoint 出 7 项指标，确认脚本可用（数值不重要）。
- [x] **步骤 4**：记录峰值 RSS（`loss.csv` 最后一列最大值），提交。

## 任务 1.4：小规模运行（测速 + 验证训练动态）

- [ ] **步骤 1**：3 类（bottle 物体、hazelnut 物体、grid 纹理），40 epoch，默认模板数：
  ```bash
  PYTHONPATH=official/RAID/RAID scripts/run_bg.sh s1_official_small_seed0 \
    python official/RAID/RAID/run_train_mvtec.py --dataset MVTec --data_root data/mvtec_ad --device cpu \
    --classes bottle,hazelnut,grid --epochs 40 --eval_every 5 --eval_start 30 --bs 16 --num_seeds 1 \
    --preprocess masking_only --faiss_on_cpu --out experiments/runs/s1_official_small_seed0
  ```
  登记到 STATUS 的 `running_jobs`，`while_waiting` 写"开始阶段 2 任务 2.1-2.3 的编码与单元测试（不做对拍）"。
- [ ] **步骤 2**：结束后：每 epoch 耗时的中位数 × (3629 / 这 3 类的训练张数) 外推全量每 epoch 耗时，× 100 + 7 次评测耗时 = 全量预计耗时，写进 STATUS 与报告。
- [ ] **步骤 3**：检查训练动态：loss 单调下降趋势；e=30 是最后一个纯稠密 epoch 的评测，e=35/40 是启用路由后的评测，后者不应低于前者 2 个百分点以上（否则记录，进入全量前不处理，但在报告里分析）。
- [ ] **步骤 4**：提交。

## 任务 1.5：全量基线训练

- [ ] **步骤 1**：确认资源（`free -g` ≥ 22 GB 可用、磁盘 ≥ 20 GB、`uptime` 负载 < 4），然后：
  ```bash
  PYTHONPATH=official/RAID/RAID scripts/run_bg.sh s1_official_full_seed0 \
    python official/RAID/RAID/run_train_mvtec.py --dataset MVTec --data_root data/mvtec_ad --device cpu \
    --epochs 100 --eval_every 10 --eval_start 30 --bs 16 --num_seeds 1 \
    --preprocess masking_only --faiss_on_cpu --out experiments/runs/s1_official_full_seed0
  ```
  登记 STATUS（`expected_end` 用任务 1.4 的外推值；`on_finish`："运行任务 1.6"；`while_waiting`："阶段 2 任务 2.1-2.6 的编码与单元测试"）。
- [ ] **步骤 2**：等待期间每隔几小时（不必更频繁）`scripts/check_run.sh s1_official_full_seed0 20` 看一眼：epoch 在推进、loss 非 NaN、RSS ≤ 20 GB。异常则按 `docs/02` §4.2 处理；若是机器重启导致中断，用 `--resume` 重新 `run_bg.sh` 启动。
- [ ] **步骤 3**：结束后确认 `metrics_epoch100.json` 与 `checkpoints/epoch100.pth` 存在。提交 `loss.csv`、`metrics_*.json`、`config.json`（checkpoint 被 git 忽略）。

## 任务 1.6：完整评测与定性素材

- [ ] **步骤 1**：
  ```bash
  PYTHONPATH=official/RAID/RAID scripts/run_bg.sh s1_official_full_evalfull \
    python official/RAID/RAID/eval_full_mvtec.py --data_root data/mvtec_ad --device cpu \
    --ckpt experiments/runs/s1_official_full_seed0/checkpoints/epoch100.pth \
    --vectordb experiments/runs/s1_official_full_seed0/vectordb --out experiments/runs/s1_official_full_seed0
  scripts/wait_run.sh s1_official_full_evalfull 120
  ```
  期望：`eval_full/metrics_full.json`、`results.md`、`maps.npy` 生成；耗时 < 1 h。
- [ ] **步骤 2**：把 `results.md` 的表与论文 Table 1 并排放进报告；按 `docs/02` §2.1 判定。
- [ ] **步骤 3**：用 `scripts/plot_official_curves.py`（新写）画 loss 曲线与每 10 epoch 的 I-AUROC/P-AUROC 曲线到 `reports/figures/s1_loss.png`、`reports/figures/s1_metrics.png`。
- [ ] **步骤 4**：提交。

## 任务 1.7：论文-代码差异核对

- [ ] 逐条核对 `docs/01` 第 4 节 Q1-Q14，在该表中新增一列"阶段 1 核对结果"（属实 / 不属实 + 说明），新发现追加 Q15+。
- [ ] 提交 `docs/01` 的修改。

## 任务 1.8：阶段报告与验收

- [ ] 写 `reports/阶段1_官方代码基线报告.md`（模板见 `docs/03`），必含：补丁清单摘要、三级运行的耗时/内存表、全量基线 7 项指标分类别表 + 与论文对比、曲线图、差异核对结论、验收结论、返工记录。
- [ ] 若判定为"失败"：按 `docs/02` §4.3 诊断清单逐条排查并记录；注意官方代码本身就可能与论文有 gap，排查重点是我们的补丁有没有改变行为（对比 `git diff`）、数据有没有问题、评测协议是否正确。最多 2 次全量重跑。
- [ ] 更新 STATUS（阶段 1 验收结果；`next_action: 阶段 2 任务 2.x`），journal，提交 `[阶段1] 报告与验收`。
