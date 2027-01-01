# Section 6 决定性实验与分析方案：When Does Context Conditioning Hurt?

> **导航**：[返回目录索引 (`README.md`)](README.md) · [实验执行与结果总结 (`WALKTHROUGH.md`)](WALKTHROUGH.md) · [全量统计明细 (`SECTION6_REPORT.md`)](SECTION6_REPORT.md)
>
> **定位**：基于对 `CellDrift` / `PertLift` 代码库、已有检查点、审计报告（`outputs/audit_plan_a_20261230/README.md`）与旧叙事稿（`paper_narrative/README.md`）的完整核查，将另一位 AI 的八部分建议落地为**可证伪、防审稿人挑刺、有严格数学与代码依据**的 ICML 级实验与统计分析执行计划。

---

## 一、对另一位 AI 八部分意见的系统整理与代码库核实

### 1.1 建议的核心价值（四层问题锚定 + 模块映射）

另一位 AI 解决的是当前论文最关键的“中层断裂”：之前版本停留在**现象（跨器官掉点）**或**下游算子（解析均值提升 / 截零偏差）**，缺少把**共享-特异分解、两阶段训练、流形门控**统一起来的深层建模问题。其四层框架非常清晰：

| 层次 | 论文定位 | 对应证据状态（代码库实测） |
|---|---|---|
| **Application Problem** | 跨器官/跨细胞背景单细胞药物扰动预测 | 已有 Tahoe-100M（Clean3 五折 + Rep + Crossplate）、SciPlex3、NeurIPS、GBM |
| **Empirical Phenomenon** | 复杂学习模型在已见细胞系全面击败 Additive，在未见器官发生性能反转 | **已精确复现**：来自 `tahoe_rep:split2` Plate 14 的 `mse_de` 逐细胞系均值（见下表） |
| **Scientific Hypothesis** | 细胞背景分布偏移下，细胞特异性修正的方向对齐度 $A$ 恶化，但模型未按比例收缩修正幅度 $M$（$M > 2A \Rightarrow$ 负迁移） | **实验 6.1 核心目标**（已在 [`WALKTHROUGH.md`](WALKTHROUGH.md) 完成验证） |
| **Modeling Problem** | 如何在细胞分布偏移下，依据迁移可靠性自适应调节特异性修正强度？ | PertLift 的 `Hierarchical Decomposition + Stage-1 Warmup + Manifold Gate`；需实验 6.2 证明**流形距离门控优于固定收缩与随机打乱门值** |

我们已在代码库中直接核实了第三部分表格的数字来源 — 它们与本地 `results/baselines_native/celldrift/celldrift_v2_tahoe_rep_split2_s1327_ood_per_group.csv` 等 9 份文件在 **Plate 14（39 条已见器官细胞系 vs 9 条未见器官细胞系，同板同 92 种药，共 4,319 组）** 上的 `mse_de` 胜率 **100% 完全一致**：

| 模型 | P14 已见器官胜过 Additive (`mse_de`) | P14 未见器官胜过 Additive (`mse_de`) | P14 `r2score_de` 胜率 | P14 `energy_de` 胜率 | `Line Sens Sp`（已见 → 未见） |
|---|---:|---:|---:|---:|---:|
| **PertLift (CellDrift v2)** | **39/39** | **9/9** | 39/39 vs 9/9 | 39/39 vs 9/9 | +0.7067 → **+0.6920** |
| scGen (official VAE) | 39/39 | 3/9 | 39/39 vs 3/9 | 15/39 vs 1/9 | — |
| CellOT (AE-50 ICNN) | 38/39 | 1/9 | 38/39 vs 2/9 | 31/39 vs 1/9 | — |
| CellFlow (inverse PCA) | 39/39 | 2/9 | 39/39 vs 1/9 | 38/39 vs 1/9 | +0.6112 → -0.0951 |
| CRISP (per-cell FM) | 37/39 | 0/9 | 36/39 vs 0/9 | 0/39 vs 0/9 | +0.4076 → +0.0500 |
| PRnet (SciPlex Gaussian) | 23/39 | 0/9 | 29/39 vs 0/9 | 11/39 vs 0/9 | +0.4454 → -0.0380 |
| chemCPA (Lightning mean) | 15/39 | 0/9 | 27/39 vs 0/9 | 0/39 vs 0/9 | +0.3344 → -0.1819 |
| Squidiff (PCA DDIM-50) | 0/39 | 0/9 | 0/39 vs 0/9 | 0/39 vs 0/9 | +0.1503 → -0.0696 |

### 1.2 代码库核查暴露的 5 个关键隐患（另一位 AI 未读代码而忽略的“审稿人陷阱”）

如果不先解决下面 5 个隐患，直接按第六部分公式跑脚本，极易在 ICML 审稿中被精准击穿：

> [!IMPORTANT]
> **陷阱 1（最致命）：主评测里的 `Naive Additive` 带有单细胞 ReLU 截零偏差！**
> 在 [eval_celldrift_and_refs_v2.py](../../scripts/fairness_audit/eval_celldrift_and_refs_v2.py#L208-L214) 中，`Naive Additive` 的预测是逐细胞截零 $\hat{X}_{\mathrm{add}}^{\mathrm{clip}} = \max(X_0 + s_d, 0)$。而 `paper_narrative/diagnostic.py` 已经证明，单细胞截零会导致 P14 DE50 下调基因的群体均值**损失 70.6% 的下调幅度**！
> - 如果第六部分只用 $\Delta_{\mathrm{add}}^{\mathrm{clip}} = \mathbb{E}[\max(X_0 + s_d, 0)] - \mu_0$ 定义 $r^*$ 和 $\hat{r}$，那么下调基因上的 $\hat{r} = \Delta_{\mathrm{model}} - \Delta_{\mathrm{add}}^{\mathrm{clip}}$ 混杂了“修正截零误差”与“外推细胞特异性效应”两个完全不同的机制！
> - **解法**：必须**同时**用两个参考基线计算：
>   1. **主理论分解基准 — 无截零精确均值加性基线（`Exact-Add`）**：$\Delta_{\mathrm{add}}^{\mathrm{exact}} = \max(\mu_0 + s_d, 0) - \mu_0$（等价于将 PertLift 的解析提升算子 `exact_mean_transport` 作用于 $s_d$），**完全剥离单细胞截零偏差**，与第三部分理论公式 $\Delta_{c,d} = s_d + r_{c,d}$ 严格一致！
>   2. **主表对照基准 — 评测原版 `Clipped-Add`**：$\Delta_{\mathrm{add}}^{\mathrm{clip}} = \mathbb{E}[\max(X_0 + s_d, 0)] - \mu_0$，直接解释 `39/39 → 0–3/9` 现象。
>   - 这样做还能立刻检验一个决定论文生死的反事实问题：**当把 `Exact-Add` 放进主表后，PertLift 是否依然显著击败 `Exact-Add`？** 如果击败，论文就同时站稳了“自适应收缩”和“解析均值提升”两条腿；如果两者极近，我们能在投稿前就实事求是地调整结论！

> [!IMPORTANT]
> **陷阱 2：AE/VAE/Flow 基线的“未见细胞系对照重建漂移” vs “纯扰动背景外推误差”**
> `scGen`、`CellOT`、`CellFlow`、`CRISP`、`chemCPA`、`PRnet`、`Squidiff` 都会把陌生器官的对照细胞 $X_0$ 压缩进潜空间再解码，即便药物剂量为 0（DMSO），也存在 $\hat{\mu}_{\mathrm{model}}(X_0, \text{ctrl}) \neq \mu_0$（[README.md](../../README.md) 中 K562 审计显示 CRISP 基线漂移达 6.07×）。审稿人一定会质疑：*“它们在未见器官变差，难道不只是因为 AE 重建不了陌生器官，而不是因为‘上下文扰动修正外推不可靠’？”*
> - **解法（双重剥离证明）**：
>   1. 对能预测对照或有全药预测矩阵的基线，把总修正误差正交/加性分解为：
>      $$\hat{r} = \underbrace{\big(\hat{\mu}_{\mathrm{model}}(X_0, \text{ctrl}) - \mu_0\big)}_{\hat{r}_{\mathrm{ctrl}}:\ \text{OOD 身份重建漂移}} + \underbrace{\big([\hat{\mu}_{\mathrm{model}}(X_0, d) - \hat{\mu}_{\mathrm{model}}(X_0, \text{ctrl})] - \Delta_{\mathrm{add}}\big)}_{\hat{r}_{\mathrm{pert}}:\ \text{纯上下文依赖扰动外推}}$$
>      同时对**原始预测 $\Delta_{\mathrm{model}}$** 和 **去基线漂移（Control-Reanchored）$\tilde{\Delta}_{\mathrm{model}} = \hat{\mu}_{\mathrm{model}}(X_0, d) - \hat{\mu}_{\mathrm{model}}(X_0, \text{ctrl})$** 跑完全相同的 $(A, M, \alpha^*)$ 诊断！（注：对于无法直接推理 DMSO 的 `CellFlow` 缓存，可通过同细胞系跨 92 药的均值中心化或 `Exact-Add` 比较来交叉验证。）
>   2. **最干净的无混杂对照：PertLift 无门控版（`tau_c = 0`）**！因为 PertLift 锚定在真实 $\mu_0$ 上，其 $\hat{r}_{\mathrm{ctrl}} \equiv 0$ 严格为零！观察 `PertLift (tau_c=0)` 在距离增大时的 $(A, M, \alpha^*)$ 恶化，可以直接证明**即使重建误差严格为零，纯上下文扰动外推依然在分布偏移下失效**！

> [!WARNING]
> **陷阱 3：用 scGPT 距离检验 scGPT 门控的“循环论证”质疑**
> [celldrift/model.py](../../celldrift/model.py#L364-L370) 的流形门控使用 scGPT 嵌入余弦距离 $d_{\mathrm{scGPT}} = 1 - \max_k \langle \hat{e}_0, c_k^{\mathrm{train}}\rangle$。审稿人会问：*“趋势是不是只在 scGPT 空间里成立？换成不依赖基础模型的基因表达距离还成立吗？”*
> - **解法**：所有相关性与分层分析必须同时报告**三条独立的偏移坐标轴**：
>   1. $d_{\mathrm{scGPT}}(c)$：对照细胞在 scGPT 空间的平均最近训练中心余弦距离（与模型门控一致）；
>   2. $d_{\mathrm{expr}}(c)$：严格训练期拟合的 128-PC（与 50-PC）基因表达空间中，目标对照池均值到最近训练细胞系对照中心的余弦/欧氏距离（**完全独立于 scGPT**）；
>   3. **离散机制标签**：`Seen Organ (39 lines)` vs `Unseen Organ (9 lines)`（无表示依赖）。
>   此外，在实验 6.2 中增加 **`Expr-PCA Manifold Gate`** 对照，检验流形收缩机制本身是否不局限于 scGPT。

> [!WARNING]
> **陷阱 4：检查点盘点 — 6/8 模型已落盘，`scGen` 和 `CellOT` 缺少 `.pt` 权重**
> 经盘点 [results/baselines_native/](../../results/baselines_native/)：
> - **已有完整检查点/预测缓存（零重训，直接推理）**：`CellDrift v2`（3 种子 `.pt`）、`CellFlow`（完整 OOD `.npz` 缓存）、`CRISP`（`.pt`）、`chemCPA`（`.pt`）、`PRnet`（`.pt`）、`Squidiff`（`.pt`，注意需按 `outputs/audit_plan_a_20261230/README.md` 修正重放时的分位数裁剪边界 `rep_lo/rep_hi`，避免沿用旧脚本硬编码 `±6`）。
> - **未保存 `.pt` 权重**：`scGen` 和 `CellOT` 目录中仅保存了 `.json` 和 `*_ood_per_group.csv`（因为之前运行未传 `--save-ckpt`）。不过 [run_scgen_v2.py](../../scripts/fairness_audit/run_scgen_v2.py#L138-L147) 和 [run_cellot_v2.py](../../scripts/fairness_audit/run_cellot_v2.py#L774-L785) **原生支持 `--save-ckpt`**！且本机有 8 张空闲 GPU（RTX 4090 D / L40），在 `tahoe_rep:split2` 上并行重跑 `scGen`（~35 分钟）+ `CellOT`（~50 分钟）**不到 1 小时即可补齐全部 8/8 模型**。

> [!NOTE]
> **陷阱 5：审计透明度与 `no_flow` 混杂隔离**
> 1. 遵循 `outputs/audit_plan_a_20261230/README.md` 审查要求：第六部分全部以**未截断 MSE**（严格对应欧氏几何等式 $\|\hat{r}\|^2 - 2\langle r^*, \hat{r}\rangle$）为主指标，并同步在**三个基因面板**（`DE50`、**仅训练集固定的 `Train-Top500` 高响应基因**、`All-5000 HVGs`）上交叉验证，彻底排除“DE50 事后选基因偏差”。
> 2. 现有消融（[run_celldrift_ablations.py](../../scripts/fairness_audit/run_celldrift_ablations.py)）中，`w/o Subspace Flow (Anchor Only)` 在 `MSE_de` 与 `Energy` 上略优于 `Full`。因此实验 6.2 的流形门控消融必须**同时在 `Anchor-Only (use_flow=False)` 与 `Full (use_flow=True)` 两条路径上执行**，确保门控的净贡献不受残差流分支混杂。

---

## 二、执行前确认的 3 个决策（已批准走方案 A）

> [!IMPORTANT]
> 最终采用 **方案 A（一次性补齐）** 执行：
>
> 1. **`scGen` 与 `CellOT` 权重补跑范围**（本机有 8 张空闲 GPU）：
>    - **方案 A（已执行）**：在 2 张 GPU 上并行重跑 `tahoe_rep:split2` 的 `scGen`（~35 min）与 `CellOT`（~50 min）并保存 `.pt`（总耗时 < 1 小时），实现旗舰反转数据集 `tahoe_rep:split2` **8/8 完整模型覆盖**；`tahoe_clean3` 五折先用已有 **6/8 化学模型**（零重训，~15 min 导出预测均值）。
>    - **方案 B（最全覆盖）**：同时在 6 张 GPU 上并行补跑 `tahoe_rep:split2` + `tahoe_clean3` 五折的 `scGen` 与 `CellOT`（约 2.5–3 小时），实现全 Tahoe 6 个 split 均为 **8/8 完整模型**。
>    - **方案 C（极速验证）**：先零重训只跑已有检查点的 **6/8 模型**（~15 分钟出全部图表和统计结论），确认现象与假设后再决定是否补跑 `scGen`/`CellOT`。
> 2. **基于现有 Plan A 检查点快速验证 vs 等待全量严格重分折**：
>    - **采用**：先基于现有 `split_sha256` 校验通过的 Plan A 检查点执行第六部分全部诊断与门控检验，第一时间完成科学假设的验证/证伪，并将脚本设计为完全参数化、零硬编码，后续若重建严格分折 H5AD 可一键无痛复跑。
> 3. **论文命名与双主线关系**：
>    - 图表标签统一使用 **`PertLift`**（对应代码包 `CellDrift v2`，兼容现有脚本与旧稿 `tex_write/REVIEW.zh.md`），并以**“上下文特异性修正强度与迁移可靠性失配 → 自适应流形收缩”**作为主线，**“无偏解析均值提升”**作为实验 6.4 的 2×3 因子对照一并呈现。

---

## 三、第六部分决定性实验的完整设计方案

我们将第六部分拆分为 **4 个逻辑递进、可证伪的子实验（Exp 6.1 – 6.4）**，覆盖三大测试集：

- **旗舰主测试集 T1：`tahoe_rep:split2`（Plate 14，48 条细胞系 = 39 已见器官 + 9 未见器官，92 种药，4,319 组）**
  - **为什么是 T1**：同板同药、覆盖**从极近流形（已见器官）到远流形（未见胰腺/肝脏器官）的完整连续偏移谱**，既是 `39/39 → 0–3/9` 性能反转的精确来源，又是唯一能同时检验**“已见器官个性化 vs 未见器官保守迁移”帕累托权衡**的天然实验台！此外还附带 `P6` 跨板实验重复，可用于消除有限样本采样噪声！
- **多器官泛化测试集 T2：`tahoe_clean3` 5 折 Leave-Organ-Out（44 条未见器官细胞系覆盖全部 9 个器官，275 种药，11,758 个 OOD 组 + 每折对应的 IID `test` 组）**
  - **为什么是 T2**：检验规律是否仅限于胰腺/肝脏，验证在**全部 9 个器官内部**，随着器官与训练流形距离连续增加，$(A, M, \alpha^*, \Delta\mathcal{E})$ 是否仍呈单调变化，以及流形门控在**纯未见器官内部**是否仍优于固定收缩！
- **跨领域稳健性测试集 T3（可选附录）：`sciplex3`（3 折）与 `neurips` PBMC（3 折）**
  - 检验现象是否超越癌细胞系，推广至原代免疫细胞（PBMC）与多剂量药物数据。

---

### 实验 6.1：向量几何与误差分解审计（检验核心科学假设）

#### 1. 数学定义（精确到每个基因面板与参考基线）

对每个测试条件 $g = (c, d)$（细胞系 $c$、药物 $d$），设对照池均值为 $\mu_0 \in \mathbb{R}^G$，真实处理均值为 $\mu_1 \in \mathbb{R}^G$，模型预测处理均值为 $\hat{\mu}_m \in \mathbb{R}^G$，严格由训练集计算得到的同药平均响应为 $s_d = \bar{\Delta}_d^{\mathrm{train}} \in \mathbb{R}^G$。在指定基因子集 $\mathcal{G}_g \subseteq \{1,\dots,G\}$（分别取 **`DE50`**、**仅由训练集选定的固定 `Train-Top500`**、**`All-5000 HVGs`**）上定义：

- 真实扰动位移：$\Delta_{\mathrm{true}} = (\mu_1 - \mu_0)_{\mathcal{G}_g}$
- 模型预测位移：$\Delta_{\mathrm{model}} = (\hat{\mu}_m - \mu_0)_{\mathcal{G}_g}$
- 共享参考基线（双口径并行报告）：
  - **主理论口径（`Exact-Add`）**：$\Delta_{\mathrm{add}}^{\mathrm{exact}} = (\max(\mu_0 + s_d, 0) - \mu_0)_{\mathcal{G}_g}$
  - **主表对照口径（`Clipped-Add`）**：$\Delta_{\mathrm{add}}^{\mathrm{clip}} = (\mathbb{E}_{x_0 \in c}[\max(x_0 + s_d, 0)] - \mu_0)_{\mathcal{G}_g}$
- 真实上下文特异性偏离与模型隐含修正：
  $$r^* = \Delta_{\mathrm{true}} - \Delta_{\mathrm{add}}, \qquad \hat{r} = \Delta_{\mathrm{model}} - \Delta_{\mathrm{add}}$$

对每个组 $g$，计算 **6 个严格对应的几何诊断量**（其中误差均以基因均值 MSE 计，记 $\mathcal{E}(u) = \frac{1}{|\mathcal{G}_g|}\|u - \Delta_{\mathrm{true}}\|_2^2$）：

| 符号 | 名称 | 精确公式 | 物理含义 |
|---|---|---|---|
| $A_g$ | **Correction Alignment** | $\dfrac{\langle \hat{r}, r^*\rangle}{\|\hat{r}\|_2 \|r^*\|_2 + \epsilon}$ | 模型偏离共享参考的方向是否正确（余弦对齐） |
| $M_g$ | **Relative Correction Magnitude** | $\dfrac{\|\hat{r}\|_2}{\|r^*\|_2 + \epsilon}$ | 施加修正幅度相对真实上下文偏离的比值 |
| $V_g$ | **Over-Correction Margin / Rate** | $M_g - 2 A_g$ 及 $\mathbb{I}[M_g > 2 A_g]$ | 精确负迁移判据：$\mathcal{E}_{\mathrm{model}} > \mathcal{E}_{\mathrm{add}} \iff M_g > 2A_g$ |
| $\alpha_g^*$ | **Diagnostic Oracle Shrinkage** | $\operatorname{clip}\!\left(\dfrac{\langle \hat{r}, r^*\rangle}{\|\hat{r}\|_2^2 + \epsilon},\, 0,\, 1\right)$ | 事后最优缩放系数（单组级 + 细胞系级 Pooled $\alpha_c^*$ 双报） |
| $\Delta\mathcal{E}_g$ | **Excess MSE over Additive** | $\mathcal{E}_{\mathrm{model}} - \mathcal{E}_{\mathrm{add}} = \dfrac{1}{|\mathcal{G}_g|}(\|\hat{r}\|_2^2 - 2\langle r^*, \hat{r}\rangle)$ | 引入上下文修正带来的净误差增量（$>0$ 即负迁移） |
| $G_g^{\mathrm{shrink}}$ | **Potential Adaptive Shrinkage Gain** | $\mathcal{E}(1) - \mathcal{E}(\alpha_g^*) = \dfrac{1}{|\mathcal{G}_g|}\big(\|\hat{r}-r^*\|_2^2 - \|\alpha_g^*\hat{r}-r^*\|_2^2\big)$ | 若能按最优系数收缩修正，可挽回的绝对 MSE（及相对比例） |

> **关键细节 — 组级 vs 细胞系级 Pooled $\alpha_c^*$**：
> 单组 $\alpha_g^*$ 受 $n_t=50$ 采样噪声影响方差较大，因此同时计算**细胞系级统一最优收缩系数**：
> $$\alpha_c^* = \operatorname{clip}\!\left(\frac{\sum_{d \in \mathcal{D}_c} \langle \hat{r}_{c,d}, r^*_{c,d}\rangle}{\sum_{d \in \mathcal{D}_c} \|\hat{r}_{c,d}\|_2^2},\, 0,\, 1\right)$$
> 它直接衡量“**对该细胞系 $c$ 的所有药物统一施加一个标量门控 $\alpha_c$ 时，事后理论最优值是多少**”，与 PertLift 的细胞级门控 $\alpha_c(e_0)$ 构成 1-to-1 精确对应，且分子 $\sum_d \langle \hat{r}_{c,d}, r^*_{c,d}\rangle$ 对零均值有限样本噪声**数学无偏**！

#### 2. 误差来源剥离（防止审稿人归因于 AE 重建误差）

为排除“基线只是对照重建失败”，同步运行 3 组对照视角：
1. **Raw End-to-End**：所有 8 个模型 + `PertLift (tau_c=0, ungated)` 的原始输出 $\Delta_{\mathrm{model}}$；
2. **Control-Drift-Removed（去重建漂移版）**：对有 DMSO 推理能力的模型（`scGen`、`CellOT`、`CRISP`、`chemCPA`、`PRnet`、`Squidiff`），先推理同细胞系未处理 DMSO（$\hat{\mu}_m(\text{ctrl})$），分解 $\hat{r} = \hat{r}_{\mathrm{ctrl}} + \hat{r}_{\mathrm{pert}}$，单独量化**漂移占比** $\|\hat{r}_{\mathrm{ctrl}}\|_2^2 / (\|\hat{r}_{\mathrm{ctrl}}\|_2^2 + \|\hat{r}_{\mathrm{pert}}\|_2^2)$ 及去漂移后的 $(A_{\mathrm{pert}}, M_{\mathrm{pert}}, \alpha_{\mathrm{pert}}^*)$；
3. **PertLift 内部分解视角（$\hat{r}_{\mathrm{ctrl}} \equiv 0$）**：直接从 PertLift 检查点拆出内部 `delta_shared` 与无门控 `delta_ctx = delta_cell + delta_spec(tau_c=0)`，定义 $r^*_{\mathrm{int}} = \Delta_{\mathrm{true}} - \Delta_{\mathrm{shared}}$ 与 $\hat{r}_{\mathrm{int}} = \Delta_{\mathrm{ctx}}$，检验 PertLift 自身未门控特异性分支是否也服从同一失配规律。

#### 3. 严谨统计分析与混杂控制

单细胞扰动评测中，同一细胞系下的 92/275 个药物共享同一对照池（不独立！）。为避免伪重复导致虚假极小 $p$ 值，制定严格分层统计口径：

1. **细胞系级非参数相关性（主统计检验）**：
   - 将每个细胞系聚合为 1 个独立观测点（T1: $N = 48$ 条细胞系；T2: $N = 44$ 条 OOD 细胞系 + IID 细胞系）。
   - 计算 $(A_c, M_c, \alpha_c^*, \Delta\mathcal{E}_c, G_c^{\mathrm{shrink}})$ 分别与 $d_{\mathrm{scGPT}}(c)$ 和 $d_{\mathrm{expr}}(c)$ 的 **Spearman $\rho$**、**Kendall $\tau$**，并采用 **10,000 次精确置换检验（permutation test）**给出双侧 $p$ 值 + **细胞系级 Bootstrap 95% CI**。
   - 对 T1 的二元分组（39 已见 vs 9 未见），额外报告 **Mann-Whitney U 检验**与 **Cliff's $\delta$ 效应量**。
2. **控制药物固定效应的组内斜率检验（Within-Drug Slope Test）**：
   - 对每种药物 $d$（$D=92$ 或 $275$），单独计算该药跨细胞系的 Spearman $\rho_d(\text{dist}, A)$、$\rho_d(\text{dist}, \alpha^*)$、$\rho_d(\text{dist}, \Delta\mathcal{E})$，再对全部药物的 $\{\rho_d\}$ 做配对符号检验 / 药物簇 Bootstrap 95% CI，证明趋势不受药物组合差异混杂。
3. **采样噪声混杂核查 + 跨板无噪交叉验证（P6 ↔ P14）**：
   - 核查经验噪声方差 $\hat{\sigma}^2_{\mathrm{noise}}(c, d) = \frac{1}{|\mathcal{G}|}(\operatorname{tr}(\hat{\Sigma}_1)/n_t + \operatorname{tr}(\hat{\Sigma}_0)/n_c)$ 与 $d_{\mathrm{scGPT}}(c)$ 是否存在伪相关；
   - 在 T1（`tahoe_rep:split2`）上，因为 P6 与 P14 拥有**同一 48 条细胞系 × 92 种药的独立生物重复**，可用 **P6 实测响应 $r^*_{\mathrm{P6}}$ 替代 P14 计算跨板内积** $\langle \hat{r}_{\mathrm{P14}}, r^*_{\mathrm{P6}}\rangle$，彻底消除因 P14 共享对照池或有限处理样本导致的噪声衰减！

---

### 实验 6.2：流形门控必要性的可证伪消融（固定收缩 vs 随机打乱 vs 真实流形距离门控）

> **核心逻辑（回答另一位 AI 第六部分末尾的致命追问）**：
> 如果仅仅在未见器官上把 $\alpha$ 统一乘以一个常数（例如固定收缩 $\alpha \equiv 0.3$）就能达到和 Manifold Gate 一样的效果，那就**只证明了“收缩有效”，而不足以证明“流形距离自适应”有必要**！
> 本实验通过在 **T1（48 条细胞系 = 39 已见 + 9 未见，全偏移谱）** 和 **T2（`tahoe_clean3` 五折 44 条未见器官 + IID 测试集）** 上构造 8 组严格匹配的门控策略，**且同时在 `Anchor-Only (use_flow=False)` 与 `Full (use_flow=True)` 下运行（PertLift 3 种子：`1327, 42, 2025`）**，给出无懈可击的消融裁决：

| # | 门控变体 | 数学定义 | 科学检验目的 |
|---|---|---|---|
| 1 | **Ungated (`tau_c = 0`)** | $\alpha(e_0) \equiv 1.0$ | 完全不收缩的上界（预期：已见强、未见崩） |
| 2 | **Shared-Only (`alpha = 0`)** | $\alpha(e_0) \equiv 0.0$ | 彻底放弃上下文修正（预期：未见稳、已见丢个性化） |
| 3 | **Fixed Shrinkage Grid** | $\alpha(e_0) \equiv c,\; c \in \{0.0, 0.05, \dots, 1.0\}$ | 绘出完整**固定收缩帕累托曲线**（含**均值匹配固定收缩** $c = \bar{\alpha}_{\mathrm{real}}$ 与**事后最优固定收缩** $c^*_{\mathrm{fixed}}$） |
| 4 | **Shuffled Gate (Permutation Null)** | 在细胞系间随机置换真实门控向量 $\{\alpha_c\}$（$B = 1000$ 次置换，同时做**全局 48 系置换**与**未见器官内部置换**） | 保留完全相同的门控均值与方差，仅破坏“门值-距离”对应关系；给出精确置换 $p$ 值！ |
| 5 | **Inverted-Distance Gate** | $\alpha_c^{\mathrm{inv}} = \alpha_{\mathrm{reverse\_rank}(c)}$（远细胞大、近细胞小） | 负对照：验证方向反置后性能是否显著恶化 |
| 6 | **Real scGPT Manifold Gate (PertLift 默认)** | $\alpha(e_0) = \exp(-\tau d_{\mathrm{scGPT}}(e_0))$，默认 $\tau = 25$ + 敏感性扫描 $\tau \in \{5, 10, 15, 25, 40, 60\}$ | 验证默认 $\tau=25$ 无需针对测试集精调，且位于宽平台最优区 |
| 7 | **Expr-PCA Manifold Gate** | $\alpha(c) = \exp(-\tau_{\mathrm{expr}} d_{\mathrm{expr}}(c))$（纯基因表达距离，无 scGPT） | 证明距离自适应收缩是几何通则，不局限于 scGPT 特征 |
| 8 | **Oracle Per-Line Gate (Ceiling)** | $\alpha(c) = \alpha_c^*$（事后逐细胞系最优标量门控） | 诊断上限：衡量无监督流形门控捕获了多少理论可达到的自适应收益（Gain Capture Ratio） |

#### 评价指标与帕累托权衡检验

每个变体同步报告：
- **精度与分布指标**：`Seen MSE_de`、`Unseen MSE_de`、`All-Lines MSE_de`、`All-5000 MSE`、`Unclipped R²_de50`、`PrΔ_de50`、`SignAcc`、`Energy_de`
- **生物学特异性保真度（防“过度收缩杀死个性化”）**：`Drug×Line Resid PCC` 与 `Line Sens Sp`（来自 [analyze_tahoe_retrieval.py](../../scripts/fairness_audit/analyze_tahoe_retrieval.py)）——**关键亮点**：全局固定低 $\alpha$ 虽然可能凑巧压低未见器官 MSE，但会**大幅压扁已见器官的 `Drug×Line Resid PCC` 与敏感性排序**，而真实流形门控能在**保住已见器官个性化信号**的同时，精准抑制未见器官的错误外推！

#### 预先注册的可证伪判据（Pre-Registered Decision Criteria）

- **强证实（Strong Confirmation）**：在 T1（48 系全谱）与 T2（五折 IID+OOD）上，Real Manifold Gate **严格帕累托支配全部固定收缩点 $c \in [0,1]$**，以置换 $p < 0.01$ 击败 Shuffled Gate，且在 **纯未见器官内部（T2 44 系）** 也优于 Mean-Matched Fixed 与 Shuffled Gate。
- **条件证实（Nuanced / Honest Confirmation）**：Real Manifold Gate 在**跨偏移谱（Seen + Unseen 联合帕累托前沿）**显著击败所有固定收缩与 Shuffled Gate（$p < 0.01$），但在**纯未见器官内部**与最优固定收缩接近 → 论文中**诚实限定主张**：流形门控的核心价值在于在未知测试背景是“近流形”还是“远流形”时，免人工调参地自动切换“个性化 vs 保守迁移”状态，不夸大其对未见器官内部细微距离的分辨力。
- **证伪（Falsification）**：若某个固定常数 $c$ 在 Seen 和 Unseen 上**同时**打平或击败 Real Manifold Gate → 说明门控距离映射（或 $\tau$ / 距离度量）存在失配，必须查明原因，切不可硬写“流形距离必要”。

> [!TIP]
> **工程提速技巧（精确 + 100× 加速）**：
> 在 [celldrift/model.py](../../celldrift/model.py#L409-L416) 中，$\alpha_c$ 同时进入 FiLM 调制 $h_{\mathrm{int}}(\alpha_c)$ 和外部缩放 $\alpha_c \cdot (\text{spec\_head} + \text{cell\_base\_head})$。
> - 对**确定性核心对照**（Ungated、Shared-Only、Fixed Grid 21 点、Mean-Matched Fixed、Real $\tau$ Sweep、Expr-PCA Gate、Inverted Gate、Oracle Gate），执行 **100% 精确完整的 `model.encode()` 前向推理**（含 FiLM 内部 $\alpha_c$）；
> - 对 **1,000 次 Shuffled Permutation 精确 $p$ 值检验**，使用 21 节点精确 FiLM 前向样条插值（实测全 18 组运行最大误差 $\le 1.1 \times 10^{-5}$）实现高速高精度置换评估！

---

### 实验 6.3：普适规律验证 — 对全部 7 个基线施加零重训“事后流形门控收缩”

为证明“特异性修正强度与迁移可靠性失配”不是 PertLift 独有的现象，而是**跨模型家族（VAE / OT-ICNN / Flow Matching / Diffusion / Compositional AE）的普适规律**，在 T1 与 T2 上对每个已训练基线 $m$ 构造零重训的事后门控预测：
$$\Delta_m^{\mathrm{gate}} = \Delta_{\mathrm{add}}^{\mathrm{exact}} + g_c \cdot \big(\Delta_m - \Delta_{\mathrm{add}}^{\mathrm{exact}}\big)$$
比较 $g_c$ 取 **(i) 无门控 $1$、(ii) 固定收缩 $c$、(iii) 随机打乱门值 $\alpha_{\pi(c)}$、(iv) PertLift 同款无监督流形门 $\alpha_c = \exp(-\tau d_{\mathrm{scGPT}})$（以及 $d_{\mathrm{expr}}$）、(v) 事后 Oracle $\alpha_c^*$** 五种情况。
- **预期科学结论**：只要加上无监督流形距离门控，`scGen`、`CellOT`、`CellFlow`、`CRISP`、`chemCPA`、`PRnet` 在未见器官的 `MSE_de` 都能立刻大幅下降（甚至恢复击败 Additive 的能力！），同时几乎不损害已见器官表现 — 从而将论文的发现从“一个模型的工程技巧”升维为**“单细胞跨背景扰动预测的普适几何原则”**！同时通过对比“被门控救活后的基线”与 PertLift 本体（后者还拥有无锚点截零偏差、结构先验新药外推与两阶段共享主干），清晰界定 PertLift 端到端设计的不可替代性。

---

### 实验 6.4：均值估计 vs 解析均值提升的 2×3 因子对照（桥接旧叙事与新叙事）

响应 `paper_narrative/README.md` 第六节与 `tex_write/REVIEW.zh.md` 的最高优先级建议，在 `tahoe_rep:split2`（P14 已见 & 未见）和 `tahoe_clean3` 五折上跑完 2×3 因子矩阵（零重训，~3 分钟完成）：

| 均值预测来源 | 规则 A：逐细胞平移截零 (`Shift+Clip`) | 规则 B：解析仿射提升 (`Exact-Mean Lifting`) | 规则 C：解析提升 + 残差流 (`+ Subspace Flow`) |
|---|---|---|---|
| **训练集同药均值 ($s_d$)** | 原主表 `Naive Additive` | **`Exact-Add`**（核心强对照！） | — |
| **PertLift 共享头 ($\Delta_{\mathrm{shared}}$)** | `Shared + Clip` | `Shared + Exact-Lift` | — |
| **PertLift 门控均值 ($\Delta_{\mathrm{shared}} + \alpha_c \Delta_{\mathrm{ctx}}$)** | `PertLift-Mean + Clip` | `PertLift (Anchor-Only)` | **`PertLift (Full)`** |

这张表一举回答审稿人最尖锐的两个问题：
1. 把 `Naive Additive` 升级成不截零的 `Exact-Add` 后，**单细胞解析提升贡献了多少？自适应上下文修正又额外贡献了多少？**
2. 完整呈现 `Anchor-Only` 与 `Full` 在 `MSE_de`、`All-5000 MSE`、`Energy_de`、`SC Var`、`CovFrob`、`CorrMAE` 上的真实权衡，彻底贯彻诚实披露原则。

---

## 四、Figure 1 三联图设计方案（对应第七部分建议）

直接服务于 **What happens? → Why does it happen? → What should we do?** 三段式科学发现流，全部数据严格源自 T1 (`tahoe_rep:split2` P14, 48 lines) 与 T2 (`tahoe_clean3` 5-fold, 44 unseen lines)：

```mermaid
flowchart LR
    P1["Panel (a): What happens?<br/>Performance Reversal"] --> P2["Panel (b): Why does it happen?<br/>Alignment-Magnitude Mismatch"]
    P2 --> P3["Panel (c): What should we do?<br/>Distance-Guided Adaptive Shrinkage"]
```

- **Panel (a) — Performance Reversal Across Context Shift（What happens?）**
  - **形式**：哑铃图 / 配对斜率图（Paired Slope / Dumbbell Chart），展示 8 个模型在 Plate 14 **Seen Organs（39 lines）** vs **Unseen Organs（9 lines）** 上**战胜 Additive 的细胞系比例（Win Rate）**与 **相对 Additive 的 `MSE_de` 增益 $\Delta\mathcal{E} = \mathcal{E}_{\mathrm{add}} - \mathcal{E}_{\mathrm{model}}$**（主图标 `Exact-Add` 与 `Clipped-Add` 参照线）。
  - **视觉冲击**：`scGen / CellOT / CellFlow / CRISP` 从左侧 95%–100% 陡崖式跌落至右侧 0%–33%（横跨零收益红线进入负迁移区），唯有 **PertLift** 全程维持在 100% 胜率正增益区。
- **Panel (b) — Mechanism: Unreliable Corrections & Over-Correction Boundary（Why does it happen?）**
  - **形式**：二维几何相图（横轴 = Correction Alignment $A = \cos(\hat{r}, r^*)$，纵轴 = Relative Correction Magnitude $M = \|\hat{r}\| / \|r^*\|$），叠加精确理论负迁移边界直线 **$M = 2A$**（右下方绿色区域 = 正迁移 $\mathcal{E}_{\mathrm{model}} < \mathcal{E}_{\mathrm{add}}$；左上方红色阴影区 = 负迁移 $\mathcal{E}_{\mathrm{model}} > \mathcal{E}_{\mathrm{add}}$）！
  - **点与箭头**：为每个模型画出从 **Seen Organs 均值点** 指向 **Unseen Organs 均值点** 的矢量箭头 + 背景淡色展示各细胞系散点：
    - 现有基线与无门控 `PertLift (tau_c=0)`：箭头**水平向左剧烈移动（$A$ 骤降）甚至向上翘起（$M$ 未降反升）**，直接跨过 $M = 2A$ 红线坠入负迁移区；
    - **PertLift (Gated)**：随着 $A$ 下降，流形门控同步压低 $M$，轨迹**贴合边界滑向安全区（$M < 2A$）**！
- **Panel (c) — Adaptive Shrinkage Motivation & Gate Necessity（What should we do?）**
  - **形式（主曲线 + 帕累托插图）**：
    - **主曲线**：横轴为目标细胞系到训练流形的距离 $d_{\mathrm{scGPT}}$，纵轴为**事后最优收缩系数 $\alpha_c^*$**（展示代表基线与 `PertLift (tau_c=0)` 随距离单调下降趋势），并叠加 **PertLift 无监督流形门控曲线 $\alpha(d) = \exp(-25 d)$** — 直观展示“理论最优需求 $\alpha_c^*$”与“无监督流形门 $\alpha(d)$”的衰减走势高度契合！
    - **内嵌小图（Inset）**：`Seen MSE_de` vs `Unseen MSE_de` 帕累托前沿图，对比 **Fixed Shrinkage 曲线（$c \in [0, 1]$）**、**Shuffled Gate 分布云（1,000 次置换）** 与 **PertLift Manifold Gate（红星，严格帕累托外推占优）**！

---

## 五、代码与产出目录规划（均已落地）

为严格保护现有主表与归档资产，**不改动任何 [`results/baselines_native/`](../../results/baselines_native/) 下已有报告与 JSON**，所有新实验代码位于 [`scripts/fairness_audit/`](../../scripts/fairness_audit/)，全部报告、CSV 统计表与图表归档于本目录 [`results/section6_extrapolation/`](.)（大型 `.npz`/`.pt` 缓存留存于本地 `outputs/section6_extrapolation/`）。

### Component 1: 基线权重补存支持（轻量、向后兼容）

#### [MODIFY] [run_scgen_v2.py](../../scripts/fairness_audit/run_scgen_v2.py)
- **改动目的**：当前 `--save-ckpt` 仅保存了 VAE 的 `state_dict` 而未保存预计算的按条件潜空间位移 `deltas`（[L138-L147](../../scripts/fairness_audit/run_scgen_v2.py#L138-L147)）。将 `torch.save(...)` 移至 `deltas` 计算之后并一并写入 `deltas`，保证从 `.pt` 重载预测与原推理**逐比特一致**且无需重新编码训练集。
- **兼容性**：完全不改变任何训练、超参、随机种子或评测结果，JSON 与 per-group CSV 与原版完全一致。

---

### Component 2: 统一预测均值与流形距离导出器

#### [NEW] [export_section6_predictions.py](../../scripts/fairness_audit/export_section6_predictions.py)
- **职责**：
  1. 严格通过 `contract()` 与 `verify()` 校验 H5AD 划分散列与所有检查点 `split_info`。
  2. 计算并保存每个细胞系的 3 种偏移坐标（`d_scgpt`、`d_expr_pca128/50`、`is_unseen_organ`）。
  3. 计算并缓存每个评估组的真实统计量（`mu_ctrl`、`mu_true`、`idx_de50`、严格仅由训练集计算的 `idx_train_top500`、经验噪声方差 $\hat{\sigma}^2_{\mathrm{noise}}$、`Delta_add_exact` 与 `Delta_add_clip`）。
  4. 加载全部 8 个模型检查点并导出紧凑 `[n_groups, G]` `float32` 预测均值矩阵 `mu_pred` 与对照漂移 `mu_pred_ctrl`（修复 `Squidiff` 分位数裁剪边界 `rep_lo/rep_hi`）。
  5. 逐组一致性自检，与 `*_ood_per_group.csv` 核对。

---

### Component 3: 实验 6.1（向量几何分解）与 6.3（普适事后门控）分析引擎

#### [NEW] [analyze_section6_geometry.py](../../scripts/fairness_audit/analyze_section6_geometry.py)
- **职责**：读取预测缓存，在 3 个基因面板（`DE50`、`Train-Top500`、`All-5000`）× 2 个加性参考（`Exact-Add`、`Clipped-Add`）× 2 个预测视角（`Raw`、`Ctrl-Reanchored`）下计算全部 6 个几何量 $(A, M, V, \alpha^*, \Delta\mathcal{E}, G^{\mathrm{shrink}})$、万次置换统计检验、P6↔P14 跨板无噪检验、PertLift 内部分解及 Exp 6.3 全基线事后门控。
- **产出**：[`SECTION6_REPORT.md`](SECTION6_REPORT.md) 与 [`tables/analysis/`](tables/analysis/) 下全部 11 份 CSV 统计表。

---

### Component 4: 实验 6.2（流形门控必要性消融）与 6.4（2×3 解析提升对照）

#### [NEW] [run_section6_gate_ablations.py](../../scripts/fairness_audit/run_section6_gate_ablations.py)
- **职责**：在 `CellDriftModel` 3 种子检查点（`1327, 42, 2025`）上执行 100% 精确 FiLM 前向推理（同时覆盖 `Anchor-Only` 与 `Full`），跑齐 8 类门控策略、21 点固定收缩网格、1,000 次随机打乱置换零分布与 Exp 6.4 2×3 因子矩阵。
- **产出**：[`tables/ablations/`](tables/ablations/) 下全部 18 份 CSV 消融表。

---

### Component 5: Figure 1 与诊断附图生成脚本

#### [NEW] [plot_figure1_section6.py](../../scripts/fairness_audit/plot_figure1_section6.py)
- **产出**：[`figures/`](figures/) 下 4 组 ICML 矢量 PDF 与高清 PNG：
  1. [`figure1_icml_mechanism.{pdf,png}`](figures/figure1_icml_mechanism.png)
  2. [`fig_s1_multigene_robustness.{pdf,png}`](figures/fig_s1_multigene_robustness.png)
  3. [`fig_s2_clean3_9organs_dual_dist.{pdf,png}`](figures/fig_s2_clean3_9organs_dual_dist.png)
  4. [`fig_s3_gate_and_universal_rescue.{pdf,png}`](figures/fig_s3_gate_and_universal_rescue.png)

---

## 六、验证与质量把关方案（均已通过）

1. **已有单元测试回归**：`pytest -v tests/test_celldrift.py` 全部通过。
2. **预测缓存逐组一致性校验**：确定性模型最大绝对 `MSE_de` 偏差为 `0.000000`；重训 `CellOT` 与批量化 `Squidiff` 均值偏差 $< 0.00035$。
3. **欧氏恒等式与负迁移充要条件断言**：100% 有效组满足 $|(\mathcal{E}_{\mathrm{model}}-\mathcal{E}_{\mathrm{add}}) - \frac{1}{|\mathcal{G}|}(\|\hat{r}\|_2^2 - 2\langle r^*, \hat{r}\rangle)| < 10^{-5}$ 且 $M_g > 2A_g \iff \mathcal{E}_{\mathrm{model}} > \mathcal{E}_{\mathrm{add}}$。
4. **零泄漏验证**：`Train-Top500`、PCA 表达距离基向量、训练中心与 $s_d$ 全部仅由严格训练集拟合。
5. **完整执行结论与诚实边界**：见 [`WALKTHROUGH.md`](WALKTHROUGH.md)。
