# Section 6 决定性实验结果索引：When Does Context Conditioning Hurt?

> 本目录归档了 **ICML Section 6 决定性实验（Exp 6.1–6.4）** 的全部方案、图表、核心结论与原始统计表（按 **方案 A** 执行：`tahoe_rep:split2` **8/8 全部模型** + `tahoe_clean3` **五折 9 器官 11,758 OOD 组，6/6 化学模型**，3 种子复现）。

---

## 一、30 秒阅读指南（按顺序只看这 3 个文档）

1. **[`WALKTHROUGH.md`](WALKTHROUGH.md)** ⭐ **先看这个！**
   图文并茂的最终总结：包含主图 Figure 1、附图 S1–S3、四个子实验核心数字表、自动化核查结果，以及论文写作时应守住的诚实边界（5 分钟读完）。
2. **[`PLAN.md`](PLAN.md)**
   原始《Section 6 决定性实验与分析方案》：整理另一位 AI 的八部分建议、逐条剖析 5 个防审稿人陷阱、完整数学公式与预注册判据。
3. **[`SECTION6_REPORT.md`](SECTION6_REPORT.md)**
   分析脚本自动生成的全量统计与消融明细报告（按模型、基因面板、距离度量与各折给出完整 $p$ 值与置信区间）。

---

## 二、核心发现一览（Figure 1）

![Figure 1: Why Context Conditioning Hurts Under Organ Shift — Mechanism and Adaptive Shrinkage](figures/figure1_icml_mechanism.png)

- **Exp 6.1（机制验证：为什么上下文条件预测在跨器官时会翻车？）**
  即使采用完全无单细胞截零偏差的 `Exact-Add` 基准，全部主流基线在跨入未见器官时都会出现 **对齐度 $A$ 骤降 + 相对修正幅度 $M$ 反涨（+37% 至 +73%）**，越过理论红线 $M = 2A$ 坠入负迁移区；`tahoe_clean3` 9 器官的过修正率达 **77.2%–93.9%**（`PertLift` 仅 **8.6%–11.6%**，对 `Exact-Add` 取得 **132/132 全胜**）。即便完全剥离 AE/VAE 对照重建漂移，或在零重建误差的 `PertLift (Ungated)` 自身内部，事后最优收缩系数 $\alpha^*$ 依然随流形距离 $d_{\mathrm{scGPT}}$ 和独立基因表达距离 $d_{\mathrm{expr}}$ 显著单调下降。
- **Exp 6.2（流形门控必要性：距离自适应是否真的优于固定收缩与随机打乱？）**
  在 `tahoe_rep:split2`（39 已见 + 9 未见，3 种子）上，真实流形门控严格帕累托支配全部固定收缩常数，且 3/3 种子显著击败 1,000 次随机打乱门值置换零分布（$p = 0.001\text{–}0.037$）；在 `tahoe_clean3` 五折纯未见器官（15 次运行）中，15/15 次运行稳定击败打乱门与均值匹配固定收缩。
- **Exp 6.3（普适定律：给任意已训练基线套上无监督流形门能否立刻救活？）**
  **零重训**将 PertLift 同款无监督门 $\alpha_c = \exp(-25 d_{\mathrm{scGPT}})$ 直接套到 7 个基线上，未见器官 `MSE_de` 立即暴降 **31%–56%**（`scGen` 未见胜率 `1/9 → 8/9`、`CellOT/CellFlow` `1/9 → 7/9`），且全部 8/8 模型均显著击败打乱门值（$p = 0.001\text{–}0.014$）。
- **Exp 6.4（2×3 因子对照：解析均值提升 vs 自适应上下文修正各贡献了多少？）**
  在 `tahoe_clean3` 五折上，将 `Naive Additive` 升级为无截零 `Exact-Add` 降低 `MSE_de` 11.6%（`0.0935 → 0.0826`）；在此基础上 `PertLift Gated + Exact-Mean Lifting` 进一步再降 **35.6%**（`0.0532`），并将未截断 `R²_de` 从 `-0.439` 翻正至 `+0.125`。

---

## 三、目录结构与复现脚本

| 路径 | 内容 |
|---|---|
| [`WALKTHROUGH.md`](WALKTHROUGH.md) | 图文总结（含 Figure 1 + S1–S3 与核心结论表） |
| [`PLAN.md`](PLAN.md) | Section 6 实验设计、数学定义与防审稿人陷阱方案 |
| [`SECTION6_REPORT.md`](SECTION6_REPORT.md) | 全量自动化统计检验明细报告 |
| [`figures/`](figures/) | 4 组 ICML 矢量 PDF 与高清 PNG（`figure1_icml_mechanism`, `fig_s1`–`fig_s3`） |
| [`tables/analysis/`](tables/analysis/) | Exp 6.1 & 6.3 原始 CSV 汇总表（细胞系级几何、相关性、P6 无噪检验、内部分解、事后门控） |
| [`tables/ablations/`](tables/ablations/) | Exp 6.2 & 6.4 原始 CSV 汇总表（6 划分 × 3 种子门控消融、21 点固定收缩网格、2×3 因子矩阵） |
| [`scripts/fairness_audit/`](../../scripts/fairness_audit/) | 完整复现脚本：[`run_scgen_v2.py`](../../scripts/fairness_audit/run_scgen_v2.py)、[`export_section6_predictions.py`](../../scripts/fairness_audit/export_section6_predictions.py)、[`analyze_section6_geometry.py`](../../scripts/fairness_audit/analyze_section6_geometry.py)、[`run_section6_gate_ablations.py`](../../scripts/fairness_audit/run_section6_gate_ablations.py)、[`plot_figure1_section6.py`](../../scripts/fairness_audit/plot_figure1_section6.py) |

> 注：大型二进制预测缓存（`outputs/section6_extrapolation/cache/`，~10 GB）与重训检查点（`outputs/section6_extrapolation/ckpts/`，~75 MB）保留在本地未上传至 GitHub，可通过上述脚本完全复现。
