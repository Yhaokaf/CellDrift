# CellDrift

**Manifold-Gated Decoupled Mean-Subspace Transport for Strict Zero-Shot Single-Cell Perturbation Prediction**

`CellDrift` predicts single-cell transcriptional responses to chemical perturbations across **unseen cell types, unseen organs, unseen patients, unseen compounds, and unseen sequencing technologies**—with **zero out-of-distribution (OOD) control leakage**, faithful single-cell distribution preservation, and **zero loss-balancing hyperparameters**.

---

## Unified Strict Native Benchmark Suite (4 Multi-Scale Datasets · 21 Splits · 221 Verified Runs)

Every single benchmark below evaluates **CellDrift v2** against **7 strict unmodified upstream baselines**: 5 chemical-conditioned models across all 21 splits (`CellFlow` JAX OT-FM `100k` micro-steps, `CRISP` official `Trainer` with per-cell `X_scGPT`, `chemCPA` official Lightning `201 ep`, `PRnet` official SciPlex Gaussian `100 ep`, `Squidiff` upstream diffusion `DDIM-50`) plus **2 classical non-chemical baselines** (`CellOT` official 50-dim `AutoEncoder` + per-condition `100k`-iter `ICNN` OT on GPU, `scGen` official `SCGEN` VAE `batch_size=32, early_stopping=True`) across all **16 seen-drug splits** (strictly **`N/A`** on the 5 unseen-drug splits), alongside **3 non-learned reference baselines** (`Naive Additive`, `No-Change Control`, `Drug-Blind 0.5x`), under the **identical `split_sha256`-verified zero-leakage protocol** (100% of OOD cell-type/organ/patient controls removed from training, HVGs, RDKit scalers, and PCA bases; exact same OOD cohorts; unified `CleanDEGAuditor` GPU evaluator). Full master compendium: [`results/UNIFIED_BENCHMARK_MASTER_REPORT.md`](results/UNIFIED_BENCHMARK_MASTER_REPORT.md) and canonical verified CSV: [`results/baselines_native/matched_s1327.csv`](results/baselines_native/matched_s1327.csv).

---

### 1. Flagship Benchmark: Multi-Plate Tahoe-100M (Plan A: 8 Learned Models × 8 Splits, 1.15M Cells)

Full per-fold, biology, replicate-ceiling & mode-collapse reports: [`results/baselines_native/plan_a_reports/PLAN_A_MASTER_RESULTS.md`](results/baselines_native/plan_a_reports/PLAN_A_MASTER_RESULTS.md) and [`results/baselines_native/plan_a_reports/tahoe_clean3_plan_a_report.md`](results/baselines_native/plan_a_reports/tahoe_clean3_plan_a_report.md).

#### 1.1 `tahoe_clean3` — 5-Fold Leave-Organ-Out Cross-Validation (44/48 Cell Lines, 9 Organs, 11,758 OOD Groups)

Dataset: `Plate 3 + Plate 12 + Plate 6` (`696,823` cells, `5,000` HVGs, `275` non-overlapping drugs, `48` cancer cell lines across 5 strict Leave-Organ-Out folds: `Breast/CNS/Uterus`, `Pancreas/Liver`, `Skin/Esoph-Stom`, `Bowel`, `Lung`). **Bold** marks the best learned model.

| Method (`seed=1327`, 5-Fold Macro Avg) | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | CovFrob ↓ | Up25 PrΔ ↑ | Bal50 PrΔ ↑ | Train(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CellDrift v2 (Full)** | **0.9020** | **0.6878** | **0.7936** | **0.9255** | **0.0583** | **0.6702** | 0.4973 | **0.827** | 6.33 | **0.3386** | 0.48 | **2.324** | **0.2890** | **0.5688** | **201** |
| scGen (official VAE) | 0.7629 | 0.5718 | 0.6579 | 0.8075 | 0.1018 | 0.4820 | 0.4428 | 0.592 | **5.90** | 0.8410 | 0.16 | 2.761 | 0.0497 | 0.4322 | 5,117 |
| CellOT (AE-50 ICNN) | 0.7261 | 0.5567 | 0.6365 | 0.7852 | 0.1037 | 0.4702 | 0.4306 | 0.597 | 6.04 | 0.8297 | 0.18 | 2.745 | 0.0286 | 0.4230 | 8,701 |
| CellFlow (inverse PCA) | 0.7237 | 0.5416 | 0.6201 | 0.7734 | 0.1116 | 0.4357 | 0.4007 | 0.581 | 6.47 | 0.7889 | 0.25 | 2.696 | 0.0237 | 0.3930 | 3,328 |
| CRISP (per-cell FM) | 0.4699 | 0.4916 | 0.5253 | 0.7033 | 0.1331 | 0.4916 | **0.5137** | 0.741 | 8.04 | 1.0057 | 0.31 | 3.748 | 0.0646 | 0.4439 | 5,729 |
| PRnet (SciPlex Gaussian) | 0.5848 | 0.4602 | 0.5199 | 0.6911 | 0.1544 | 0.3712 | 0.3762 | 0.603 | 12.38 | 0.8446 | **0.98** | 3.361 | -0.0521 | 0.3734 | 3,787 |
| chemCPA (Lightning mean) | 0.5940 | 0.4598 | 0.5199 | 0.6955 | 0.1551 | 0.3639 | 0.3608 | 0.580 | 7.81 | 1.4329 | 0.11 | 3.140 | -0.0453 | 0.3693 | 11,010 |
| Squidiff (PCA DDIM-50) | 0.3283 | 0.3560 | 0.3768 | 0.6199 | 0.2085 | 0.3309 | 0.3231 | 0.442 | 9.24 | 1.3171 | 0.30 | 2.798 | -0.0213 | 0.3377 | 379 |
| *Naive Additive (Ref)* | *0.9283* | *0.6060* | *0.7187* | *0.9201* | *0.0935* | *0.6657* | *0.4831* | *0.705* | *10.35* | *0.5266* | *0.92* | *3.026* | *0.3347* | *0.5863* | *0* |
| *No-Change Control (Ref)* | *0.9131* | *0.5441* | *0.6610* | *0.8804* | *0.1345* | *0.0000* | *0.0000* | *0.000* | *11.78* | *0.6668* | *0.93* | *3.225* | *0.0000* | *0.0000* | *0* |
| *Drug-Blind 0.5x (Ref)* | *0.6940* | *0.5495* | *0.6097* | *0.8804* | *0.1882* | *0.2146* | *0.7243* | *0.930* | *8.59* | *1.0692* | *0.47* | *2.557* | *-0.2125* | *0.2462* | *0* |

- **Only Learned Model Beating `Naive Additive` and `No-Change` on Both Mean & Distribution**: Even after adding unmodified `scGen` (`R²_de50 = 0.5718`) and `CellOT` (`0.5567`)—which outperform all 5 chemical baselines on seen-drug leave-organ-out—**every upstream baseline still trails `Naive Additive` (`0.6060`) and suffers severe variance collapse (`SC Var = 0.11–0.31`, `Energy = 0.789–1.433`)**. **CellDrift v2** leads the best baseline (`scGen`) by **`+11.6 pts R²_de50`**, **`-42.7% MSE`**, **`-59.7% Energy`**, **`+18.8 pts PrΔ`**, and **`+23.5% SignAcc`** while training **`25×–43×` faster**.
- **5-Fold Aggregated Oncology Biology (44/48 Cell Lines, 11,758 OOD Groups)**: CellDrift v2 ranks **#1 across 9/9 held-out organs** (beating `Naive Additive` and all 7 upstream baselines on every organ in `R²_de50 / MSE / Energy`), **12/12 driver-mutation strata** (`KRAS`, `TP53`, `BRAF`, `PIK3CA`, `CDKN2A`, `EGFR` Mut & WT), **6/7 precision-oncology targeted-therapy × mutation contexts**, and **24/25 Fine-MOA drug classes on `R²_de50` (23/25 on `PrΔ`)** ([full biology report](results/baselines_native/plan_a_reports/tahoe_clean3_5fold_biology_report.md)).

#### 1.2 `tahoe_rep:split2` — Cross-Plate Biological Replicate (`P6 → P14`, 5,147 Groups) & Experimental Ceiling

| Method | Overall (5,147g)<br>`R²_de50 / MSE / PrΔ / Energy` | Hardest: `P6→P14` Unseen Organs (828g)<br>`R²_de50 / MSE / PrΔ / Energy` | Unseen Organs `Top500-PertGenes` vs `P6↔P14` Ceiling<br>`Top-1 ↑ / MRR ↑ / Drug×Line Resid PCC ↑ / Line Sens Sp ↑` |
|---|---|---|---|
| *P6 Experimental Replicate (Ceiling)* | *—* | *—* | *23.8% / 0.3455 / +0.1038 / +0.6304* |
| **CellDrift v2 (Full)** | **0.8835 / 0.0401 / 0.6660 / 0.3055** | **0.8788 / 0.0441 / 0.6146 / 0.3368** | **17.4% / 0.2821 / +0.0620 / +0.6920** |
| CellFlow (inverse PCA) | 0.8688 / 0.0532 / 0.6543 / 0.4813 | 0.8263 / 0.0788 / 0.5196 / 0.6815 | 6.4% / 0.1423 / +0.0334 / -0.0951 |
| scGen (official VAE) | 0.8682 / 0.0539 / 0.6541 / 0.5843 | 0.8440 / 0.0693 / 0.5713 / 0.7338 | — |
| CellOT (AE-50 ICNN) | 0.8664 / 0.0547 / 0.6407 / 0.5724 | 0.8244 / 0.0826 / 0.5209 / 0.7936 | — |
| CRISP (per-cell FM) | 0.8418 / 0.0695 / 0.6350 / 0.8464 | 0.7892 / 0.1116 / 0.5411 / 0.9077 | 13.9% / 0.2320 / +0.0318 / +0.0500 |
| PRnet (SciPlex Gaussian) | 0.8304 / 0.0817 / 0.5490 / 0.5988 | 0.7914 / 0.1126 / 0.4846 / 0.7599 | 1.8% / 0.0731 / +0.0058 / -0.0380 |
| chemCPA (Lightning mean) | 0.8238 / 0.0916 / 0.5463 / 0.9832 | 0.7807 / 0.1249 / 0.4624 / 1.2226 | 1.2% / 0.0564 / -0.0029 / -0.1819 |
| Squidiff (PCA DDIM-50) | 0.7091 / 0.1759 / 0.4762 / 1.2858 | 0.6910 / 0.2022 / 0.4360 / 1.4426 | 10.9% / 0.2088 / +0.0096 / -0.0696 |
| *Naive Additive (Ref)* | *0.8432 / 0.0667 / 0.5973 / 0.4686* | *0.8516 / 0.0642 / 0.5824 / 0.4717* | *27.5% / 0.4095 / 0.0000 / 0.0000* |

On the uncheatable **`P6 → P14` Unseen Organs** mechanistic benchmark (where `Naive Additive = 0.0000`), **CellDrift v2** captures **`59.7%`** of the experimental replicate ceiling in double-centered `Drug × Cell-Line` interaction residual (`+0.0620` vs `0.1038`, ~2× next best) and reaches **`Line Sensitivity Sp = +0.6920 / Pr = +0.7034`** (while all 5 baselines collapse to `-0.18` to `+0.05`). Full report: [`tahoe_rep_split2_retrieval_residual.md`](results/baselines_native/plan_a_reports/tahoe_rep_split2_retrieval_residual.md).

#### 1.3 `tahoe_crossplate` — Cross-Plate Unseen Drugs (`1.15M` Cells) & True Dual Zero-Shot

| Method | **TRUE DUAL ZERO-SHOT** (`split_dual_f2`, Unseen Organ + Unseen Drug, 1,656g)<br>`R² ↑ / R²_de50 ↑ / MSE_de ↓ / SignAcc ↑ / Energy ↓ / CovFrob ↓` | `split_newdrug` (8,619g) Mode-Collapse & Centered Retrieval (`Top500`)<br>`Pred Drug-Cos (GT=0.306) / All Top-1 ↑ / Shared-Scaff Top-1 ↑ / MRR ↑` |
|---|---|---|
| **CellDrift v2 (Full)** | **0.9205 / 0.6745 / 0.0776 / 0.818 / 0.4338 / 2.186** | **0.537** / 3.40% / 10.69% / 0.0829 |
| CellFlow (inverse PCA) | 0.7464 / 0.5858 / 0.1118 / 0.553 / 0.8105 / 2.552 | 0.913 *(collapsed)* / 2.48% / 8.50% / 0.0730 |
| chemCPA (Lightning mean) | 0.6071 / 0.5126 / 0.1486 / 0.600 / 1.4150 / 2.999 | 1.000 *(collapsed)* / 1.29% / 2.97% / 0.0564 |
| PRnet (SciPlex Gaussian) | 0.5966 / 0.5076 / 0.1502 / 0.630 / 0.8116 / 3.053 | 0.971 *(collapsed)* / 1.96% / 6.68% / 0.0677 |
| CRISP (per-cell FM) | 0.5480 / 0.4980 / 0.1455 / 0.692 / 1.0262 / 3.357 | 0.653 / **3.84%** / **12.48%** / **0.0879** |
| Squidiff (PCA DDIM-50) | 0.4407 / 0.3609 / 0.2145 / 0.410 / 1.3701 / 2.647 | 0.994 *(collapsed)* / 3.69% / 11.88% / 0.0857 |
| *No-Change Control (Ref)* | *0.9354 / 0.6162 / 0.1132 / 0.000 / 0.5834 / 2.742* | *Drug-Blind Line Mean: `1.000` / `1.11%` / `3.49%` / `0.0564` (raw `PrΔ=0.5378`!)* |

- **True Dual Zero-Shot**: **All 5 applicable chemical baselines collapse below `No-Change Control` (`R²_de50 = 0.6162, Energy = 0.5834`)** (`CellOT` and `scGen` have no chemical encoder and are strictly `N/A`); **CellDrift v2** is the **ONLY** learned model beating `No-Change` across both Shared Scaffold (`0.6583 vs 0.5826`) and Novel Scaffold (`0.6745 vs 0.6233`).
- **Unseen-Drug Mode-Collapse Audit**: 4/5 baselines suffer catastrophic cross-drug collapse (`Pred Drug-Cos = 0.913–1.000`). Once mean-centered, **CellDrift v2** outperforms `CellFlow` (`Top-1 3.40% vs 2.48%`, Shared Scaffold `10.69% / 11.35%` [`3.25×` random]), while showing transparently that on truly Novel Scaffolds all 6 2D-descriptor models remain near chance (`1.5–2.3%` vs ceiling `21.9%`). Full audit: [`tahoe_crossplate_split_newdrug_specificity.md`](results/baselines_native/plan_a_reports/tahoe_crossplate_split_newdrug_specificity.md).

---

### 2. Multi-Domain Strict Native Benchmarks: SciPlex3 Cancer, NeurIPS 2023 PBMC & GBM Patient Tumor

All 3 additional benchmarks were run under the **exact same strict native 8-model protocol (`seed=1327`, `split_sha256` verified; `CellOT` and `scGen` strictly `N/A` on unseen-drug splits)**. Full per-split tables: [`results/baselines/summary_tables.md`](results/baselines/summary_tables.md), [`results/dual_zeroshot/dual_zeroshot_summary.md`](results/dual_zeroshot/dual_zeroshot_summary.md), [`results/gbm/gbm_summary.md`](results/gbm/gbm_summary.md).

| Dataset (Macro Avg, Strict Native v2) | Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Energy ↓ | SC Var | CovFrob ↓ | Up25 PrΔ ↑ | Bal50 PrΔ ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SciPlex3 Cancer (Standard)**<br>*(3 splits, 581K cells, 5K HVGs, 188 drugs, 4 doses)* | **CellDrift v2 (Full)** | **0.9681** | **0.5234** | **0.6677** | **0.8306** | 0.0143 | 0.2960 | 0.2203 | 0.640 | **0.1411** | **0.78** | **0.323** | **+0.3051** | **+0.2312** |
| | scGen (official VAE) | 0.8468 | 0.5046 | 0.6146 | 0.6267 | **0.0118** | **0.3232** | 0.2776 | 0.551 | 0.2409 | 0.07 | 0.418 | +0.1343 | +0.2185 |
| | CellFlow (inverse PCA) | 0.7154 | 0.4117 | 0.5043 | 0.5138 | 0.0199 | 0.2273 | 0.2875 | 0.509 | 0.3242 | 0.10 | 0.399 | -0.0059 | +0.1632 |
| | CellOT (AE-50 ICNN) | 0.5813 | 0.3824 | 0.4636 | 0.4740 | 0.0260 | 0.2030 | 0.3244 | 0.511 | 0.5229 | 0.04 | 0.485 | -0.0536 | +0.1978 |
| | chemCPA (Lightning mean) | 0.5076 | 0.3736 | 0.4492 | 0.4683 | 0.0312 | 0.2075 | 0.4477 | 0.717 | 0.5886 | 0.03 | 0.555 | -0.0176 | +0.1994 |
| | PRnet (SciPlex Gaussian) | 0.4598 | 0.3517 | 0.4188 | 0.4348 | 0.0383 | 0.1653 | 0.4392 | 0.685 | 0.5235 | 0.85 | 0.524 | -0.0119 | +0.1519 |
| | CRISP (per-cell FM) | 0.0949 | 0.3205 | 0.3606 | 0.4108 | 0.0495 | 0.2201 | **0.6209*** | **0.817*** | 0.8482 | 0.00 | 0.971 | +0.0058 | +0.1924 |
| | Squidiff (PCA DDIM-50) | 0.3017 | 0.3119 | 0.3710 | 0.4048 | 0.0512 | 0.0740 | 0.2285 | 0.385 | 0.7004 | 0.25 | 0.545 | -0.1482 | +0.1153 |
| | *No-Change Control (Ref)* | *0.9710* | *0.5142* | *0.6646* | *0.8896* | *0.0179* | *0.0000* | *0.0000* | *0.000* | *0.1545* | *0.98* | *0.343* | *0.0000* | *0.0000* |
| **SciPlex3 Dual Zero-Shot**<br>*(3 `split_drugs*` folds, `unseen_ct_unseen_drug`; `CellOT`/`scGen` N/A)* | **CellDrift v2 (Full)** | **0.8692** | **0.4498** | **0.5553** | **0.7916** | 0.0935 | 0.2387 | 0.2038 | 0.679 | **0.6568** | **0.72** | 1.057 | **+0.2877** | +0.2575 |
| | CellFlow (inverse PCA) | 0.7133 | 0.4203 | 0.4962 | 0.6204 | **0.0685** | 0.4727 | 0.5395 | 0.712 | 0.6840 | 0.09 | **0.928** | +0.0765 | +0.4076 |
| | chemCPA (Lightning mean) | 0.5443 | 0.3792 | 0.4234 | 0.5621 | 0.0867 | 0.4862 | **0.6199*** | 0.772 | 1.0560 | 0.04 | 1.015 | +0.0468 | **+0.4413** |
| | PRnet (SciPlex Gaussian) | 0.5285 | 0.3560 | 0.4052 | 0.5341 | 0.0910 | **0.4955** | 0.5764 | 0.744 | 0.7366 | 0.71 | 0.979 | +0.0409 | +0.4299 |
| | CRISP (per-cell FM) | 0.1865 | 0.3428 | 0.3695 | 0.4925 | 0.0958 | 0.4855 | 0.6083 | **0.796*** | 1.0916 | 0.00 | 1.373 | +0.0948 | +0.4412 |
| | Squidiff (PCA DDIM-50) | 0.3340 | 0.3113 | 0.3492 | 0.4914 | 0.1133 | 0.3507 | 0.4587 | 0.606 | 1.0138 | 0.22 | 0.991 | -0.0718 | +0.3590 |
| | *No-Change Control (Ref)* | *0.8662* | *0.4358* | *0.5436* | *0.7799* | *0.1027* | *0.0000* | *0.0000* | *0.002* | *0.6931* | *0.94* | *1.101* | *0.0000* | *0.0000* |
| **NeurIPS 2023 PBMC**<br>*(3 splits, 240K cells, 18,211 genes)* | **CellDrift v2 (Full)** | **0.9513** | **0.5273** | **0.5827** | 0.6479 | 0.4491 | 0.5351 | 0.3502 | 0.683 | **1.7484** | **0.90** | 16.702 | **+0.1543** | +0.5867 |
| | CellOT (AE-50 ICNN) | 0.9404 | 0.5217 | 0.5811 | 0.6338 | 0.4427 | **0.6706** | **0.5981** | 0.717 | 2.1446 | 0.10 | **12.156** | +0.1297 | **+0.6664** |
| | CRISP (per-cell FM) | 0.9044 | 0.5187 | 0.5795 | 0.6298 | **0.3875** | 0.6297 | 0.5820 | **0.766** | 2.4526 | 0.07 | 13.052 | +0.1325 | +0.5881 |
| | scGen (official VAE) | 0.9506 | 0.5149 | 0.5779 | **0.6659** | 0.4833 | 0.6331 | 0.5744 | 0.684 | 2.2239 | 0.09 | 13.378 | +0.0813 | +0.6244 |
| | CellFlow (inverse PCA) | 0.9126 | 0.4736 | 0.5371 | 0.6505 | 0.7828 | 0.4997 | 0.4602 | 0.521 | 2.2403 | 0.25 | 35.735 | +0.0353 | +0.4983 |
| | chemCPA (Lightning mean) | 0.9149 | 0.4411 | 0.5173 | 0.6543 | 0.8365 | 0.4232 | 0.4502 | 0.663 | 3.5514 | 0.05 | 14.810 | -0.0170 | +0.4141 |
| | Squidiff (PCA DDIM-50) | 0.8338 | 0.3697 | 0.4458 | 0.6366 | 1.2917 | -0.0070 | 0.0736 | 0.378 | 3.6685 | 0.13 | 16.126 | +0.0028 | +0.0894 |
| | PRnet (SciPlex Gaussian) | 0.7499 | 0.3182 | 0.3873 | 0.6002 | 2.2077 | 0.2307 | 0.3480 | 0.738 | 4.1449 | 0.89 | 25.516 | -0.0497 | +0.3854 |
| **GBM Patient Tumor**<br>*(Slice-Matched: `PW034`, `PW032`; see [full 4-patient report](results/gbm/gbm_summary.md))* | **CellDrift v2 (Full)** | 0.8283 | **0.5909** | **0.6701** | **0.8101** | **0.1088** | **+0.3995** | 0.2674 | 0.635 | **0.4871** | 0.51 | 3.851 | **+0.3526** | **+0.3143** |
| | scGen (official VAE) | **0.8335** | 0.5631 | 0.6541 | 0.7763 | 0.1205 | +0.2298 | 0.3138 | 0.710 | 0.6578 | 0.08 | **3.696** | +0.0709 | +0.1448 |
| | CellOT (AE-50 ICNN) | 0.7713 | 0.5405 | 0.6327 | 0.7625 | 0.1226 | +0.2628 | 0.3671 | 0.700 | 0.8759 | 0.11 | 3.721 | +0.0698 | +0.2035 |
| | PRnet (SciPlex Gaussian) | 0.7339 | 0.5183 | 0.6219 | 0.7681 | 0.1261 | +0.2998 | 0.4351 | 0.735 | 0.6864 | **1.12** | 4.171 | +0.1045 | +0.2339 |
| | CellFlow (inverse PCA) | 0.8114 | 0.5033 | 0.6074 | 0.7683 | 0.1336 | +0.1414 | 0.0349 | 0.595 | 0.5934 | 0.07 | 4.207 | +0.2054 | +0.0293 |
| | CRISP (per-cell FM) | 0.6722 | 0.4861 | 0.5859 | 0.7628 | 0.1277 | +0.3419 | **0.4927*** | **0.775*** | 1.1827 | 0.00 | 4.670 | +0.1131 | +0.2745 |
| | chemCPA (Lightning mean) | 0.6907 | 0.4046 | 0.5286 | 0.7289 | 0.1536 | +0.2395 | 0.3455 | 0.695 | 1.3989 | 0.00 | 3.922 | +0.1198 | +0.1480 |
| | Squidiff (PCA DDIM-50) | 0.2745 | 0.1302 | 0.2359 | 0.6290 | 0.2311 | +0.0554 | 0.1140 | 0.570 | 1.2548 | 0.06 | 3.796 | -0.0810 | +0.0638 |
| | *No-Change Control (Ref)* | *0.8619* | *0.5280* | *0.6504* | *0.7633* | *0.1230* | *0.0000* | *0.0000* | *0.000* | *0.5058* | *0.81* | *4.367* | *0.0000* | *0.0000* |

> \* **Zero-Anchored Downregulation Artifact & Single-Cell Variance Audit**: Including unmodified `CellOT` and `scGen` strengthens the non-chemical baseline bar on seen-drug tasks (`CellOT` leads NeurIPS `PrΔ_de50 = 0.6706` and `CovFrob = 12.16`; `scGen` beats all 5 chemical baselines on Tahoe 5-Fold `0.5718`, SciPlex3 `0.5046`, and GBM `0.5631`). Crucially, however, **both `CellOT` (`SC Var = 0.04–0.18`) and `scGen` (`SC Var = 0.07–0.16`) still collapse single-cell variance by 6–25×** due to low-dimensional AE/VAE bottlenecks, **cannot generalize to unseen compounds (`N/A`)**, and **trail `CellDrift v2` on `R²_de50`, `R²_de100`, `Energy`, and `Up25 PrΔ` across EVERY SINGLE ONE of the 6 strict benchmarks**. Meanwhile, **CellDrift v2 remains the ONLY learned model beating `No-Change Control` in `R²_de50` and `Energy` across all 6 strict benchmarks**.

---

### 3. Specialized Mechanistic & Cross-Platform Analyses (Strict Native v2 Checkpoints)

- **PBMC-Bench Cross-Platform Zero-Shot Transfer (9 Sequencing Technologies, Zero Retraining, 4,039 Evals)**: Applying saved NeurIPS `split / split2 / split3` checkpoints directly to external `PBMC-Bench` (`31,021` cells, `13,346` overlapping genes):
  - `unseen_split2 (B / CD4+ T, n=1,431)`: **CellDrift v2** `SignAcc = 0.7230, PrΔ = +0.5667, SpΔ = +0.5498, MSE_Δ = 0.721, Up25 = +0.2442` vs `CRISP (per-cell)` `0.4620 / +0.2153 / +0.0911 / 5.004 / +0.0709` (**6.9× lower MSE_Δ**).
  - `unseen_split3 (NK / CD8+ T, n=2,370)`: **CellDrift v2** `SignAcc = 0.6141, PrΔ = +0.3805, MSE_Δ = 0.384` vs `CRISP` `0.2575 / -0.1248 / 1.853` (**CRISP collapses negative**).
  - `unseen_split (Monocytes, n=238)`: **CellDrift v2** `PrΔ = +0.3293, Up25 = +0.2270, MSE_Δ = 1.179` vs `CRISP` `+0.0659 / +0.0446 / 2.980` (**5× higher PrΔ & Up25**). Full table: [`results/pbmc_bench/pbmc_bench_summary.md`](results/pbmc_bench/pbmc_bench_summary.md).
- **SciPlex3 K562 4-Dose Pharmacological Response Curves (`10 nM → 10 μM`)**: Out-of-the-box **CellDrift v2** achieves **`Top-30 Curve PCC = 0.863`**, **`97%` monotonicity**, **`Global 748-pt PCC = 0.667 (#1)`**, **`Global Sp = 0.640 (#1)`**, and **`10 μM Rank Sp = 0.731 (#1)`** (vs `CRISP 0.671 / 0.313 / 0.402`, `chemCPA -0.068 / 0.605 / 0.100`, `CellFlow 0.933 / 0.663 / 0.729`).
- **K562 CML GSEA & Baseline-Collapse Audit (`187` Drugs)**: Even with per-cell `X_scGPT` and Lightning 201 ep, `CRISP` (`6.07×` global baseline shift) and `chemCPA` (`4.90×`) still trigger **128/128 (100%)** false-positive GSEA hits; `CellDrift v2` avoids baseline collapse (`0.48×`) and ranks #1 in raw potency Spearman (`0.7310`, `AUROC = 0.8602`; after median-centering across drugs, `CellFlow` reaches `deb_auroc = 0.8881` despite `3.98×` baseline shift). Full report: [`results/k562_drug_screening/k562_gsea_summary.md`](results/k562_drug_screening/k562_gsea_summary.md).
- **NeurIPS `split2` Single-Cell Gene-Gene Co-Expression Fidelity (`158` Groups)**: **CellDrift v2** ranks **#1** in `CovFrob = 19.66` (vs `CRISP 24.70`, `Naive Additive 27.52`, `chemCPA 30.82`, `CellFlow 82.29`), **#1** in `Gene Corr PCC = 0.6356`, and **#1** in `Gene Corr MAE = 0.0740` (**4.1× lower** than `CRISP 0.3066`, `chemCPA 0.3037`, `CellFlow 0.3139`).

---

### 4. CellDrift v2 3-Seed Stability (`63` Runs Across All `21` Splits) & 21-Split Compute Efficiency

| Benchmark (`seeds = 1327, 42, 2025`) | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Tahoe-100M `clean3` (5-Fold LOO)** | 0.9026 ± 0.0006 | 0.6873 ± 0.0013 | 0.7931 ± 0.0014 | 0.0582 ± 0.0003 | 0.6688 ± 0.0025 | 0.3389 ± 0.0017 |
| **SciPlex3 Cancer (3-Split Std)** | 0.9686 ± 0.0004 | 0.5236 ± 0.0004 | 0.6686 ± 0.0008 | 0.0143 ± 0.0000 | 0.2927 ± 0.0033 | 0.1412 ± 0.0003 |
| **SciPlex3 Dual Zero-Shot (3-Split)** | 0.8689 ± 0.0009 | 0.4492 ± 0.0008 | 0.5549 ± 0.0003 | 0.0934 ± 0.0001 | 0.2541 ± 0.0111 | 0.6550 ± 0.0013 |
| **NeurIPS 2023 PBMC (3-Split)** | 0.9515 ± 0.0003 | 0.5267 ± 0.0016 | 0.5813 ± 0.0013 | 0.4599 ± 0.0077 | 0.5373 ± 0.0030 | 1.7687 ± 0.0143 |
| **GBM Slice-Matched (`PW034`, `PW032`)** | 0.8294 ± 0.0048 | 0.6014 ± 0.0140 | 0.6775 ± 0.0117 | 0.1056 ± 0.0037 | 0.4114 ± 0.0293 | 0.4753 ± 0.0096 |

**Total Training Time Across All Applicable Splits (`seed=1327`)**: **CellDrift v2** takes **`0.94 hours`** total across all 21 splits (`111s` median, `6.68M` params) — **12.0× faster than `PRnet` (`11.28h`, 21 splits)**, **14.7× faster than `scGen` (`13.85h`, 16 splits)**, **16.0× faster than `CellFlow` (`15.01h`, `71.8M` params)**, **24.6× faster than `CRISP` (`23.09h`)**, **35.3× faster than GPU-batched `CellOT` (`33.16h`, 16 splits)**, **42.1× faster than `chemCPA` (`39.41h`)**, and **14.1× faster inference than `Squidiff` (`214s` vs `15.2s` median)**. Full report: [`results/icml_analyses/icml_analyses_report.md`](results/icml_analyses/icml_analyses_report.md).

---

### 5. CellDrift v2 Mechanistic Component Ablations (8 Variants × 3 Tahoe Benchmarks)

| Variant (`seed=1327`) | `tahoe_clean3:split2` (Unseen Organ)<br>`R²_de50 / MSE / PrΔ / SignAcc / Energy` | `split_newdrug` (Unseen Drug)<br>`R²_de50 / MSE / PrΔ / SignAcc / Energy` | `split_dual_f2` (Dual Zero-Shot)<br>`R²_de50 / MSE / PrΔ / SignAcc / Energy` |
|---|---|---|---|
| **CellDrift v2 (Full)** | **0.7169 / 0.0592 / 0.6721 / 0.824 / 0.3330** | **0.6740 / 0.0698 / 0.4506 / 0.844 / 0.4062** | **0.6918 / 0.0664 / 0.4913 / 0.841 / 0.3881** |
| `w/o v2 Chem Encoder (Legacy RDKit)` | 0.7287 / 0.0560 / 0.6965 / 0.857 / 0.3168 | 0.6580 / 0.0707 / **0.4021 (-0.049)** / 0.804 / 0.4225 | 0.6788 / 0.0694 / **0.4481 (-0.043)** / 0.806 / 0.4041 |
| `w/o Cell Manifold Gate (tau_c=0)` | 0.6876 / 0.0669 / **0.6174 (-0.055)** / **0.693 (-13.1%)** / 0.3765 | 0.6770 / 0.0673 / 0.4567 / 0.819 / 0.3987 | 0.6892 / 0.0669 / 0.4857 / 0.799 / 0.3920 |
| `w/o Drug Manifold Gate (tau_d=0)` | 0.7169 / 0.0592 / 0.6721 / 0.824 / 0.3330 *(exact invariant)* | 0.6638 / 0.0710 / **0.4248 (-0.026)** / 0.807 / 0.4169 | 0.6844 / 0.0677 / **0.4688 (-0.023)** / 0.816 / 0.3968 |
| `w/o scGPT FiLM (Shared Head Only)` | 0.7171 / 0.0634 / 0.6640 / 0.904 / 0.3405 | 0.6571 / 0.0774 / **0.3901 (-0.061)** / 0.847 / 0.4396 | 0.6792 / 0.0720 / **0.4433 (-0.048)** / 0.856 / 0.4126 |
| `w/o Stage-1 Warmup (Joint)` | 0.7047 / 0.0636 / 0.6638 / 0.769 / 0.3553 | 0.6527 / 0.0761 / **0.3921 (-0.059)** / 0.777 / 0.4438 | 0.6720 / 0.0745 / **0.4410 (-0.050)** / 0.762 / 0.4260 |
| `w/o Anchor Residual (128-PCA Recon)` | **0.6110 / 0.0972 / 0.5311 / 0.570 / 0.7412** *(SCVar→0.22)* | 0.7023 / 0.0609 / *0.6261** / 0.604 / 0.5311 *(SCVar→0.21)* | 0.6741 / 0.0749 / 0.5733 / 0.593 / 0.6111 *(SCVar→0.21)* |
| `w/o Subspace Flow (Anchor Only)` | 0.7385 / 0.0544 / 0.6894 / 0.866 / 0.3102 | 0.6773 / 0.0677 / 0.4537 / 0.852 / 0.4002 | 0.6971 / 0.0647 / 0.4970 / 0.853 / 0.3813 |

> \* **Controlled Proof of the PCA-Projection Artifact**: Replacing CellDrift's exact-mean anchor with direct 128-PCA reconstruction (`w/o Anchor Residual`) collapses unseen-organ accuracy (`R²_de50 0.7169 → 0.6110`, `Energy 0.333 → 0.741`, `SCVar 0.50 → 0.22`), yet artificially inflates raw `PrΔ` on `split_newdrug` (`0.4506 → 0.6261`)—reproducing `CellFlow`'s `0.6277` batch-projection artifact while degrading `SignAcc` (`0.844 → 0.604`) and `CorrMAE` (`0.063 → 0.159`). Full table: [`results/ablations/ablation_summary.md`](results/ablations/ablation_summary.md).

---

## Method Overview (`CellDrift v2`)

```text
Control single cells x0 [N, G] (mean mu0)  +  scGPT embeddings e0 [N, 512]  +  Drug (RDKit, ECFP4/FCFP4, ID, dose)
       │
       ▼  1. Chemical Encoder v2 & Orthogonal Cell / Drug Manifold Gating
  • Train-only standardized RDKit 2D descriptors + train-only rank-64 SVD of [ECFP4, FCFP4]
    + Tanimoto/RDKit analog-attention over seen training drugs + dropped drug ID, scaled by Softplus doser.
  • Unsupervised cell-manifold gate:  d_cos = 1 - max_k <e0_norm, c_k^train>,   alpha_c(e0) = exp(-tau_c * d_cos)
  • Unsupervised drug-manifold gate:  d_chem = 1 - max_j s_chem(d, d_j^train),  alpha_d(d)  = exp(-tau_d * d_chem)
    (exact invariant alpha_d = 1 for seen drugs; smoothly attenuates cell-specific interaction for novel scaffolds)
  • FiLM context interaction: h_int = (1 + 0.5*alpha_c*tanh(gamma)) * h_d + 0.5*alpha_c*tanh(beta)
       │
       ▼  2. Unbiased Population Shift Backbone  [trained strictly by L_mean]
  • delta = shared_head(h_d) + (alpha_c(e0) * alpha_d(d)) * spec_head(h_int)
  • Two-stage schedule (Stage 1 structure-only shared warmup -> Stage 2 joint) supervised directly against
    true mean shift (mu_treat - mu_ctrl) with scale-invariant energy normalization -> zero Jensen/ReLU drift.
       │
       ▼  3. Exact-Mean Single-Cell Transport Operator  T(x0; mu0, mu_hat)  [0 parameters]
  • mu_hat   = ReLU(mu0 + mean_cells(delta))
  • x_anchor = x0 * clamp(mu_hat / (mu0 + eps), max=1.0) + ReLU(mu_hat - mu0)
    Guarantees x_anchor >= 0, E[x_anchor] == mu_hat identically, smooth variance contraction on
    repressed genes, and 100% single-cell variance retention on induced/unchanged genes.
       │
       ▼  4. Decoupled r=128 PCA Subspace Conditional Flow Matching  [trained strictly by L_sub-flow]
  • Orthonormal basis U [G, 128] fitted strictly on seen training cells.
  • Stop-grad on (x_anchor, h_int) ensures disjoint parameter sets between mean and flow branches
    -> simple sum L = L_mean + L_sub-flow requires ZERO loss-weight hyperparameter lambda.
  • Inference (4-step midpoint ODE in 128-dim subspace, alpha_c-gated for distant lineages):
        x_hat = ReLU(x_anchor + Delta_z_refine @ U^T)
```

---

## Repository Structure

```text
CellDrift/
├── celldrift/
│   ├── transport.py          # Exact-mean Jensen-free single-cell transport operator T(x0; mu0, mu_hat)
│   ├── model.py              # CellDriftModel v2: Chemical Encoder v2 + Dual Manifold-Gated FiLM + Subspace Flow
│   ├── data.py               # Dataset presets (tahoe_clean3/rep/crossplate, sciplex3, neurips, gbm), ECFP4/FCFP4
│   ├── trainer.py            # Two-stage decoupled trainer (zero loss-weight hyperparameters)
│   ├── metrics.py            # GPU PerturbationEvaluator + CleanDEGAuditor
│   └── utils.py              # Seeding, JSON I/O, summary table formatter
├── scripts/
│   ├── prepare_tahoe_plan_a.py       # Multi-plate Tahoe-100M Plan A dataset builder + official scGPT extractor
│   └── fairness_audit/               # Unified strict native 6-model runners, protocol verifier & analyzers
│       ├── protocol.py               # Deterministic split_sha256 contract & zero-leakage verifier
│       ├── eval_celldrift_and_refs_v2.py
│       ├── train_cellflow_v2.py / run_cellflow_v2.py
│       ├── run_crisp_v2.py / run_chemcpa_v2.py / run_prnet_v2.py / run_squidiff_v2.py
│       ├── run_cellot_v2.py / run_scgen_v2.py  # Unmodified official CellOT (GPU CUDA Graph) & scGen
│       ├── run_celldrift_ablations.py / run_k562_gsea_v2.py / run_specialized_v2.py
│       ├── build_audit_tables.py     # Strict cohort-matched aggregator -> matched_s1327.csv (221 rows)
│       └── publish_unified_results.py # Publishes unified strict native tables across results/
├── results/
│   ├── UNIFIED_BENCHMARK_MASTER_REPORT.md  # Single master compendium (4 datasets, 21 splits, 221 rows)
│   ├── baselines_native/             # Canonical split_sha256-verified JSONs, matched_s1327.csv, plan_a_reports/
│   ├── baselines/                    # Strict native NeurIPS & SciPlex3 tables + JSONs
│   ├── dual_zeroshot/                # Strict native SciPlex3 & Tahoe Dual Zero-Shot tables + JSONs
│   ├── gbm/                          # Strict native GBM 4-patient tables + JSONs
│   ├── pbmc_bench/                   # Strict native PBMC-Bench 9-platform transfer results
│   ├── k562_drug_screening/          # Strict native K562 GSEA + debiased potency audit
│   ├── icml_analyses/                # Strict native co-expression, 4-dose, 3-seed stability & efficiency
│   ├── ablations/                    # CellDrift v2 8-variant mechanistic ablations
│   └── runs/                         # All 63 CellDrift v2 multi-seed JSONs (21 splits x 3 seeds)
├── tests/
│   └── test_celldrift.py             # Unit tests for exact-mean invariance, manifold gating & gradient decoupling
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
git clone https://github.com/Yhaokaf/CellDrift.git
cd CellDrift
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v

# Train & evaluate CellDrift v2 + non-learned reference baselines under split_sha256 contract
python scripts/fairness_audit/eval_celldrift_and_refs_v2.py \
  --datasets tahoe_clean3 --splits split split2 split3 split4 split5 \
  --seed 1327 --train-missing-celldrift

# Run strict native upstream baselines (example: sciplex3 split2)
python scripts/fairness_audit/run_crisp_v2.py    --dataset sciplex3 --split split2 --seed 1327
python scripts/fairness_audit/run_chemcpa_v2.py  --dataset sciplex3 --split split2 --seed 1327
python scripts/fairness_audit/run_prnet_v2.py    --dataset sciplex3 --split split2 --seed 1327
python scripts/fairness_audit/run_squidiff_v2.py --dataset sciplex3 --split split2 --seed 1327
python scripts/fairness_audit/run_cellot_v2.py   --dataset sciplex3 --split split2 --seed 1327 --resume
python scripts/fairness_audit/run_scgen_v2.py    --dataset sciplex3 --split split2 --seed 1327

# Build strict cohort-matched table (221 rows across 21 splits) & publish unified reports
python scripts/fairness_audit/build_audit_tables.py --seed 1327
python scripts/fairness_audit/publish_unified_results.py
```

---

## License

Released under the [MIT License](LICENSE).
