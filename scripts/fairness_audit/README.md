# CellDrift 公平性复核

本目录保留原脚本文件名。默认输出到 `results/baselines_native/`，不自动读取 `baselines_v2`、旧主实验或上游示例权重。运行前先确认训练预算。历史诊断 `diag_fast_p0.py` 需要显式传入 `--legacy`，结果不进入主表。

## 比较口径

- 使用现有 H5AD 划分列。训练集只含 train，并移除未见细胞类型误标为 train 的对照。判断未见类型时检查训练中是否有该类型的处理细胞。保留原 test 和 ood 行。数据种子默认 1327。更换种子不会重建划分列。
- 所有方法使用相同的候选样本和数据种子。各模型按自身方法构造训练批次、负例或配对，抽到的每个批次不保证相同。评估使用同一组 OOD 对照、处理组和 CleanDEG 子采样种子。
- `protocol.py` 对细胞和基因顺序、划分、药物、剂量、SMILES、对照标志、分组字段和严格训练行计算指纹。种子单独比较。指纹不覆盖表达矩阵或预存嵌入的数值，变更这些输入后应重新生成产物。沿用现有 H5AD 的特征和 DEG 定义。
- `build_audit_tables.py` 按指定种子生成 `matched_s<seed>.csv`。同一数据集和折要求各已提交方法的 OOD 分组完全一致，重复结果、指纹不符或缺组会报错。没有提交的模型不补值。普通折报告整体 OOD，药物留出折仅报告 `unseen_ct_unseen_drug`。JSON 同时保留整体 OOD。不同模型完成的折数可能不同，跨折汇总需使用共同可用折。
- 现有预设为 NeurIPS 三折、SciPlex3 六折、Tahoe Plate 3 四折、GBM 四折。GBM 第一折为 `split1`。Tahoe 使用原有 `tahoe_plate3` H5AD，未自动合并五个原始板。

## 上游入口和适配

下表记录本次核对的本地仓库短提交号。运行结果另存实际提交号和已跟踪代码的修改文件。环境和任务适配仍可能影响结果。

| 方法 | 训练和推理 | 保留的适配 |
| --- | --- | --- |
| CRISP 411f278 | Trainer.train 和 PertAE.predict。NeurIPS、GBM 沿用 nips 的 51 轮，SciPlex3、Tahoe 沿用 sci 的 26 轮 | 使用原版训练配对和逐对照细胞的 X_scGPT。关闭训练期间 OOD 评估，保留原版 IID 监控。上游 IID 代码要求 CUDA。 |
| chemCPA 43e830e | ChemCPA 和 Lightning Trainer.fit，默认 201 轮。上游 training_step、优化器和剂量网络。解码取均值 | 按药名对齐原始 RDKit 表，关闭未见细胞类型的分类协变量。使用本地 Lightning 2.6.0，上游环境文件指定 2.2.4。没有载入额外预训练权重。 |
| CellFlow 446ed60 | centered_pca、prepare_model、train 和 predict，默认 OTFM（2048×3 / 4096×3）与上游优化器 `MultiSteps(adam(5e-5), 20)`，线性逆 PCA | 训练集拟合 100 PC。使用上游 Morgan 指纹、原始处理剂量和对照 X_scGPT 类型均值；按官方化学扰动/PBMC 教程配置分模态 `[256, 256]` 条件编码 MLP、`pooling="mean"`、`linear_projection_before_concatenation=True` 及 PCA 空间非零路径噪声（NeurIPS/GBM 为 `0.5`，SciPlex3/Tahoe 为 `1.5`）。JAX 环境缺 RDKit，指纹函数在 concert 环境执行。训练器写死的 NumPy 采样种子改由 TrainSampler 接收外部生成器。默认 100,000 次 micro-step（5,000 次权重更新），批量 1,024。 |
| Squidiff abdfc27 | 上游 `create_model_and_diffusion`（`MLPModel` + `EncoderMLPModel`）、`Drug_dose_encoder`、`training_losses` 与上游 `SpacedDiffusion` DDIM（`eta=0.0`） | 保留上游模型与扩散目标，但改用正常按 epoch 轮转的 bf16 训练循环（替代上游每步重洗 DataLoader 的 `TrainLoop`）、跳过对照行的非法 SMILES（置零向量）、默认严格训练集 128 维标准化 PCA（避免 18K 基因显存爆炸与稀疏基因 DDPM 发散，另支持 `--repr gene`），以及 `steps=20000`、`bs=256`、`ddim50`（`pred_batch_size=512`）加速推理与降低显存。 |
| PRnet f19174b | run_prnet_v2.py 使用 SciPlex 配置、Drug_dose_encoder 和 PRnetTrainer.train，最多 100 轮，批量 512。预测按原版 test 的高斯分布采样。 | 跳过上游跨划分追加对照的函数。按 control_key 识别对照并按 pc_cov 固定配对。原始划分没有 valid，调度、早停和选权重均监控训练池 MSE，此值不代表独立验证性能。 |
| CellOT 522d2b9 | run_cellot_v2.py 严格复现上游 `configs/models/scgen.yaml`（Stage-1 50 维 `AutoEncoder`，`[512,512]`，`n_iters=250,000`，`Adam(1e-3, wd=1e-5)`，`StepLR(100k, 0.5)`）与 `configs/models/cellot.yaml`（Stage-2 逐条件 ICNN OT，`[64,64,64,64]`，`uniform(0,0.1)`，`Adam(1e-4, betas=(0.5,0.9))`，`fnorm_penalty=1.0`，`n_iters=100,000`，`n_inner_iters=10`，`bs=128` for GBM / `256` for 其余数据集）。 | 零改动上游架构与默认超参；通过 `torch.bmm` + 解析梯度 + CUDA Graph 在 GPU 上等价并行训练独立条件块（与上游串行 `ICNN` 数值误差 `≤1e-8`），推理加载回未修改上游 `load_cellot_model` `ICNN` 与 `AutoEncoder`；针对 18,211 基因 NeurIPS 高范数潜空间（`d²_med≈41,226`），内部验证选模 MMD 仅按目标内部验证集中位数距离防止 `exp(-γ d²)` IEEE-754 浮点下溢（`d²_med≤10` 时与上游带宽逐比特一致）。无化学编码器，未见药折严格报 `N/A`。 |
| scGen d79e1f0 | run_scgen_v2.py 直接调用未修改上游 `scgen.SCGEN`（`n_hidden=800, n_latent=100, n_layers=2, dropout_rate=0.2, kl_weight=5e-5`）与官方教程训练配置（`max_epochs=100, batch_size=32, early_stopping=True, early_stopping_patience=25`）。 | 零改动上游仓；仅在运行期为 `scvi-tools 1.3.3` 补齐 `qzm/qzv` 键名别名，并复用预编码的 `Z_train` 执行与 `SCGEN.predict()` 完全等价（误差 `≤5e-8`）的细胞类型均衡潜空间算术偏移。无化学编码器，未见药折严格报 `N/A`。 |

前 5 个学习型基线（CRISP、chemCPA、CellFlow、PRnet、Squidiff）具备分子结构编码器，完整覆盖全部 21 个普通与双零样本折；新增的 `CellOT` 与 `scGen` 无化学编码器，严格覆盖全部 16 个已见药零样本折，在 5 个未见药折（`sciplex3:split_drugs/2/3`、`tahoe_crossplate:split_newdrug`、`tahoe_crossplate:split_dual_f2`）严格通过 `seen_conditions(ctx)` 报 `N/A`、不输出部分分。

## 文件和环境

- PyTorch 入口使用 concert 环境。除 CellFlow 外，基线脚本同一次调用会训练和评测。需要后续专项分析时给 CRISP 和 chemCPA 传入 `--save-ckpt`。
- CellFlow 先在 cellflow 环境用 `train_cellflow_v2.py` 生成缓存，随后在 concert 环境用 `run_cellflow_v2.py` 评分。两步默认按数据集、折和种子定位同一份缓存。
- `eval_celldrift_and_refs_v2.py` 默认只加载已验证的本地新权重。没有权重时只评参考方法，显式的 `--train-missing-celldrift` 才会补训。参考方法沿用 scripts/baseline/common.py。
- `run_specialized_v2.py` 与 `run_k562_gsea_v2.py` 共用 predictors.py。K562 导出模型名使用 celldrift、crisp、chemcpa 或 cellflow。PBMC 跨平台分析按 NeurIPS 相应折的 OOD 构造参考值，输入按训练基因顺序补零，仅对共有基因评分。
- `test_native_protocol.py` 仅使用合成元数据和临时文件检查划分、缓存和汇总，不构造模型。

## PRnet 的本地接入

- PRnet 源码路径为 `/home1/lihx/bacdiff/baseline/PRnet/`。按单张可见 GPU 或 CPU 运行。为了兼容官方训练器，脚本保留 DataParallel 的 module 接口，并在新版 PyTorch 中忽略调度器已移除的 verbose 参数。沿用 H5AD 的表达尺度，不重复归一化。
- 使用 `--dataset`、`--split`、`--seed` 和可选的 `--save-ckpt`。默认从头训练，不读取 bacdiff 先前实验的权重。可指定 `--epochs` 和 `--batch-size`。修改预算时应记录参数。
