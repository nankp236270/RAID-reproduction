# 阶段 1：参照实现（官方代码）CPU 移植

> 目标：把官方代码移植到本机 CPU，使其能跑通冒烟测试、断点续训和完整评测，作为阶段 2 数值对拍的参照实现，并核对论文与代码的差异。
> 时间盒：1 天。验收清单：`docs/02` §3 阶段 1。
> 产物：`official/RAID/`（固定 commit + CPU 补丁）、`official/CPU_PATCH_NOTES.md`、冒烟运行结果 `experiments/runs/s1_official_smoke_seed0/`、`reports/阶段1_参照实现CPU移植报告.md`。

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

## 任务 1.4：论文-代码差异核对

- [x] 逐条核对 `docs/01` 第 4 节 Q1-Q14，在该表中新增一列"阶段 1/2 核对结果"（属实 / 不属实 + 说明），新发现追加 Q15+。
- [x] 提交 `docs/01` 的修改。

## 任务 1.5：阶段报告与验收

- [ ] 写 `reports/阶段1_参照实现CPU移植报告.md`（模板见 `docs/03`），必含：补丁清单摘要、冒烟/续训/完整评测验证结果与资源占用、检索引擎等价性实测、差异核对结论、验收结论。
- [ ] 更新 STATUS（阶段 1 验收结果），journal，提交 `[阶段1] 报告与验收`。
