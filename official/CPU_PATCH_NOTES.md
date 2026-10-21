# 官方代码 CPU 补丁说明

基准：官方 commit `e9d766eba0c994291b313b9d3678bcf44367b1e5`，补丁前提交见 `OFFICIAL_COMMIT.txt` 的 `pristine_commit`。
查看全部改动：`git diff <pristine_commit> -- official/RAID`。所有改动处在源码里以 `[CPU补丁]` 标注。
原则：只改设备、路径、依赖兼容、评测频率、日志与断点续训；不改算法与超参。

## 逐文件清单

### `RAID/run_train_mvtec.py`
| 改动 | 原因 |
|---|---|
| 删除 `os.environ["CUDA_VISIBLE_DEVICES"]`；`--device` 默认 `cpu`；`get_model(..., args.device)`（官方写死 `'cuda'`）；`set_seed` 里 cuda 种子加 `is_available` 判断 | 无 GPU |
| `--data_root` 默认 `data/mvtec_ad`（官方为作者本机路径） | docs/01 Q14 |
| `feature_guidence = ....float().to(device).clone()` | **CPU 内存别名 bug**（docs/01 Q15）：CPU 上 `from_numpy/.float()/.to('cpu')` 均不拷贝，之后对 `features2` 的原位替换会把引导特征一起改成聚类中心。`.clone()` 恢复 GPU 上的拷贝语义，不是改算法 |
| 新增参数 `--classes --n_templates --eval_every --eval_start --dense_warmup_epochs --out --resume --num_workers --threads` | 任务书 1.2 步骤 1 |
| epoch 约定：循环变量 `epoch` 保持 0 起算并原样传给 `net(..., epoch)`；日志/文件名用已完成数 `e = epoch+1`；评测条件 `e >= eval_start and (e % eval_every == 0 or e == epochs)`（官方为 `epoch > 30` 每 epoch 评测） | docs/01 Q11；e=30 评的是纯稠密阶段模型 |
| 评测传入 `epoch`（0 起算）而非 `e` | 与官方一致，保证 `epoch < dense_warmup_epochs` 的稠密判定不变 |
| 每 epoch 写 `loss.csv`（e、focal、balance、秒、RSS）；每 10 个 epoch 与最后一个 epoch 存 `checkpoints/epoch{e}.pth` 与 `last.pth`（键 `model_state_dict/optimizer_state_dict/epoch/rng`），只保留最近 2 个 + `epoch50/100` | 断点续训与监控 |
| 评测结果写 `metrics_epoch{e}.json`；`config.json` 落盘 | 记录 |
| 官方训练循环主体（检索、特征拼接、损失）逐行保留 | |
| `--resume` 且存在 `vectordb/` 时从 npz 重建索引，不重新抽模板 | 模板抽样依赖全局 `random` 状态（docs/01 Q17） |
| 结果目录 `results_{dataset}/...` 与 `time_measurements.csv` 逻辑去掉，统一用 `--out` | 与 AnomalyDINO 遗留逻辑无关 |

### `RAID/src/detection_mvtec.py`
| 改动 | 原因 |
|---|---|
| 去掉 `torch.cuda.current_device()`、`.cuda()`、`faiss.StandardGpuResources`、`index_cpu_to_gpu`；`Kmeans(gpu=False)` | 无 GPU |
| 索引：CPU 上 `IndexIVFFlat(IndexFlatL2, d, nlist).train`，检索见下方 TorchIVF | 官方 `faiss_on_cpu` 分支缺 `index` 定义（会 NameError），GPU 分支算法相同 |
| `random.sample(all_imgs, 80)` → `n_templates`（screw/wood/capsule/toothbrush 仍用全部） | 冒烟/消融需要 |
| 新增 `out_dir`：每类存 `vectordb/<class>.npz`（`cls_prototype, centroids, tokens(fp16), list_ids, template_files`） | 阶段 2 对拍与评测重建同一索引 |
| 新增 `load_vectordb()`：`quantizer.add(centroids)` + `IndexIVFFlat` + `is_trained=True` + `add(tokens)` | tokens 为 fp16，重建索引有约 1e-3 相对取整误差 |

### 检索引擎替换（`RAID/src/detection_mvtec.py: TorchIVF`）
| 改动 | 原因 |
|---|---|
| 建库仍用 `faiss.IndexIVFFlat.train` 得到聚类中心（与官方一致），但不再 `index.add`；检索改用 `TorchIVF`（逐倒排表矩阵乘 + 逐表 top-k 合并），`.quantizer`（faiss.IndexFlatL2）、`.nprobe`、`.search(x,k)` 接口保持不变 | faiss 在 CPU 上逐向量扫描倒排表，k=150 时实测单图 0.4-9 s（screw nprobe=20 达 27 s），对评测（1725 张）与对拍不可接受；官方在 GPU 上跑，没有此问题 |
| 等价性实测（真实向量库，1024 查询，k=150）：bottle/screw × nprobe 5/20，距离 max abs diff ≤1.13e-6，候选集 Jaccard 1.0000；速度 2 线程下 faiss 0.55/2.06/3.86/26.9 s → torch 0.19/0.50/0.91/1.84 s | 算法与结果不变，只换引擎 |
| 候选不足 k 时用候选集内最大有限值填充（faiss 会返回 FLT_MAX/-1） | 避免 inf 进入网络；真实库中未触发 |

### `RAID/src/moe1.py`
| 改动 | 原因 |
|---|---|
| `Router.forward`：`torch.rand(...).cuda()` → `torch.rand(..., device=x.device)` | 无 GPU |
| `NonlinearMixtureRes(..., dense_warmup_epochs=30, router_noise=True)`；`epoch < 30` → `epoch < self.dense_warmup_epochs` | 冒烟用小 warmup；默认行为不变 |
| `Router(noise=True)`：False 时不加路由噪声 | 仅对拍测试用，默认不变 |
| 第二级 MoE 首次启用路由时打印 `router enabled at epoch N` | 任务书要求的日志 |

### `RAID/dataset/dataset_multiclass.py`
| 改动 | 原因 |
|---|---|
| 删除 DTD 的 `glob` 与 `cv2.imread`；`anomaly_source()` 的 `p<0.5` 分支直接 `aug(image=img)` | docs/01 Q4：官方读 DTD 后立刻被覆盖，数据本不会被使用。副作用：RNG 消耗序列与官方不同（不影响分布） |
| `try: import imgaug... except: from dataset import aug_compat as iaa` | imgaug 与 numpy 2 不兼容（np.sctypes） |
| 新增构造参数 `classes`；`get_data_mutil_class` 排序遍历、跳过非目录、按 `classes` 过滤 | 子集运行 |

### `RAID/dataset/aug_compat.py`（新增）
imgaug 的 opencv/PIL 等价实现，逐个近似程度：
| 增强器 | 实现 | 与 imgaug 的差异 |
|---|---|---|
| `GammaContrast((0.5,2.0), per_channel=True)` | 每通道独立 gamma 的 LUT | 等价 |
| `MultiplyAndAddToBrightness` | HSV 的 V 通道 `V*mul+add` | imgaug 会随机选亮度通道（HSV/HLS/Lab 等）；这里固定 HSV-V，近似 |
| `pillike.EnhanceSharpness()` | PIL `ImageEnhance.Sharpness`，因子 U(0,2) | 等价 |
| `AddToHueAndSaturation((-50,50), per_channel=True)` | HSV：色相按 0-255 刻度换算到 0-179 后取模，饱和度截断 | 近似（取整/刻度细节） |
| `Solarize(0.5, threshold=(32,128))` | 以 0.5 概率反转 `>=threshold` 像素 | 等价 |
| `Posterize()` | 保留 n 位（n∈1-8），取量化区间中心 | 近似 |
| `Invert()` | **imgaug 默认 p=0，故恒等** | 等价（此行为即官方实际行为） |
| `pillike.Autocontrast()` | PIL `autocontrast`，cutoff∈0-20 | 等价 |
| `pillike.Equalize()` | PIL `equalize` | 等价 |
| `Affine(rotate=...)` / `Sequential` | `cv2.warpAffine` 双线性、补 0，支持 uint8/float32 2D/3D | 旋转中心与取整有亚像素差异 |
形状/dtype 测试：每个增强器 20 次随机调用均保持 shape/dtype。

### `RAID/test_eval_mvtec.py`（整文件重构，故 diff 较大；推理逻辑逐行保留）
| 改动 | 原因 |
|---|---|
| 抽出 `iter_class_inference()`：按类别流式逐图推理，推理逻辑与官方逐行一致 | 评测与 `eval_full_mvtec.py` 共用；像素级指标按类别计算，内存只留当前类 |
| `.cuda()` → `args.device`；类别子集；`feature_guidence ... .clone()` | 同上 |
| 类别预测改为在已建库类别的原型中取 argmax，再映射回 cls id | 15 类全量时与官方完全等价；子集运行时可用 |
| **保留官方 bug**：`pred_label == "screw"` 为 int 与 str 比较恒 False，测试恒用 nprobe=5 | docs/01 Q3，按任务书不修 |
| `test_anomaly_detection` 返回 dict（分类别 + 均值的 I-AUROC/P-AUROC/P-AP）；评测前后保存/恢复 torch RNG，评测内 `manual_seed(0)` | 不扰动训练随机流；Router 推理噪声可复现 |

### `RAID/eval_full_mvtec.py`（新增）
加载 checkpoint 与 `vectordb`，产出 `eval_full/{scores.csv, maps.npy(fp16), metrics_full.json, results.md}`。7 项指标：I-AUROC/I-AP/I-F1max、P-AUROC/P-AP/P-F1max（sklearn）、AUPRO（`post_eval.compute_pro` + `trapezoid(x_max=0.3)/0.3`）。像素级在 256×256 上进行（GT 为最近邻缩放）。

## 未改动
`src/expert.py`、`src/loss.py`、`src/backbones.py`、`src/post_eval.py`、`src/utils.py` 及所有 VisA 脚本保持官方原样（`backbones.py` 的 `extract_features` 对 4 维输入不搬运到 device，CPU 上无影响）。

## 验证
冒烟：`experiments/runs/s1_official_smoke_seed0/`（bottle+toothbrush，3+1 epoch，含 resume 与 eval_full，数值互相吻合）。
