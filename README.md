# CellDrift

**Manifold-Gated Decoupled Mean-Subspace Transport for Strict Zero-Shot Single-Cell Perturbation Prediction**

`CellDrift` predicts single-cell transcriptional responses to chemical perturbations across **unseen cell types, unseen organs, unseen patients, unseen compounds, and unseen sequencing technologies**—with **zero out-of-distribution (OOD) control leakage**, faithful single-cell distribution preservation, and **zero loss-balancing hyperparameters**.

---

## 1. Flagship Strict Native Benchmark: Multi-Plate Tahoe-100M (Plan A, 6 Models × 8 Splits)

All 6 learned models (**CellDrift v2** + **5 strict unmodified upstream baselines**: `CellFlow` JAX OT-FM `100k` micro-steps, `CRISP` official `Trainer` with per-cell `X_scGPT`, `chemCPA` official Lightning `201 ep`, `PRnet` official SciPlex Gaussian `100 ep`, `Squidiff` upstream diffusion `DDIM-50`) and 3 non-learned reference baselines (`Naive Additive`, `No-Change Control`, `Drug-Blind 0.5x`) are trained and evaluated under the **exact same `split_sha256`-verified zero-leakage protocol** (100% of OOD organ/cell-line controls excluded from training, HVGs, RDKit scalers, and PCA bases; exact same OOD cohorts; unified `CleanDEGAuditor` GPU evaluator). Full per-fold & stratified reports: [`results/baselines_native/plan_a_reports/PLAN_A_MASTER_RESULTS.md`](results/baselines_native/plan_a_reports/PLAN_A_MASTER_RESULTS.md) and [`results/baselines_native/matched_s1327.csv`](results/baselines_native/matched_s1327.csv).

### 1.1 `tahoe_clean3` — 5-Fold Leave-Organ-Out Cross-Validation (44/48 Cell Lines, 9 Organs, 11,758 OOD Groups)

Dataset: `Plate 3 + Plate 12 + Plate 6` (`696,823` cells, `5,000` HVGs, `275` non-overlapping drugs, `48` cancer cell lines across 5 strict Leave-Organ-Out folds: `Breast/CNS/Uterus`, `Pancreas/Liver`, `Skin/Esoph-Stom`, `Bowel`, `Lung`). **Bold** marks the best learned model.

| Method (`seed=1327`, 5-Fold Macro Avg) | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | Raw R²_de50 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | CovFrob ↓ | Up25 PrΔ ↑ | Bal50 PrΔ ↑ | Train(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CellDrift v2 (Full)** | **0.9020** | **0.6878** | **0.7936** | **-0.072** | **0.9255** | **0.0583** | **0.6702** | 0.4973 | **0.827** | **6.33** | **0.3386** | 0.48 | **2.324** | **0.2890** | **0.5688** | **201** |
| CellFlow (inverse PCA) | 0.7237 | 0.5416 | 0.6201 | -1.767 | 0.7734 | 0.1116 | 0.4357 | 0.4007 | 0.581 | 6.47 | 0.7889 | 0.25 | 2.696 | 0.0237 | 0.3930 | 3,328 |
| CRISP (per-cell FM) | 0.4699 | 0.4916 | 0.5253 | -3.707 | 0.7033 | 0.1331 | 0.4916 | **0.5137** | 0.741 | 8.04 | 1.0057 | 0.31 | 3.748 | 0.0646 | 0.4439 | 5,729 |
| PRnet (SciPlex Gaussian) | 0.5848 | 0.4602 | 0.5199 | -2.941 | 0.6911 | 0.1544 | 0.3712 | 0.3762 | 0.603 | 12.38 | 0.8446 | **0.98** | 3.361 | -0.0521 | 0.3734 | 3,787 |
| chemCPA (Lightning mean) | 0.5940 | 0.4598 | 0.5199 | -3.038 | 0.6955 | 0.1551 | 0.3639 | 0.3608 | 0.580 | 7.81 | 1.4329 | 0.11 | 3.140 | -0.0453 | 0.3693 | 11,010 |
| Squidiff (PCA DDIM-50) | 0.3283 | 0.3560 | 0.3768 | -9.202 | 0.6199 | 0.2085 | 0.3309 | 0.3231 | 0.442 | 9.24 | 1.3171 | 0.30 | 2.798 | -0.0213 | 0.3377 | 379 |
| *Naive Additive (Ref)* | *0.9283* | *0.6060* | *0.7187* | *-0.803* | *0.9201* | *0.0935* | *0.6657* | *0.4831* | *0.705* | *10.35* | *0.5266* | *0.92* | *3.026* | *0.3347* | *0.5863* | *0* |
| *No-Change Control (Ref)* | *0.9131* | *0.5441* | *0.6610* | *-1.057* | *0.8804* | *0.1345* | *0.0000* | *0.0000* | *0.000* | *11.78* | *0.6668* | *0.93* | *3.225* | *0.0000* | *0.0000* | *0* |
| *Drug-Blind 0.5x (Ref)* | *0.6940* | *0.5495* | *0.6097* | *0.331* | *0.8804* | *0.1882* | *0.2146* | *0.7243* | *0.930* | *8.59* | *1.0692* | *0.47* | *2.557* | *-0.2125* | *0.2462* | *0* |

- **Only Learned Model Beating `No-Change` and `Naive Additive`**: Under strict zero-shot OOD evaluation, **all 5 upstream baselines fall below `No-Change Control` (`R²_de50 = 0.5441, Energy = 0.6668`)**, whereas **CellDrift v2** surpasses both `No-Change` (`+14.4 pts R²_de50`, `-56.7% MSE`, `-49.2% Energy`) and `Naive Additive` (`+8.2 pts R²_de50`, `-37.6% MSE`, `-35.7% Energy`, `+12.2% SignAcc`) while training **16.6×–54.8× faster** (`201s` vs `3,328s–11,010s`).
- **3-Seed Stability (`seeds = 1327, 42, 2025`, 5-Fold Macro)**: `R² = 0.9026 ± 0.0006`, `R²_de50 = 0.6873 ± 0.0013`, `R²_de100 = 0.7931 ± 0.0014`, `MSE_de = 0.0582 ± 0.0003`, `PrΔ_de50 = 0.6688 ± 0.0025`, `SignAcc = 0.8262 ± 0.0029`, `Energy = 0.3389 ± 0.0017`, `CovFrob = 2.324 ± 0.007` ([full 24-run report](results/baselines_native/plan_a_reports/celldrift_v2_3seed_stability.md)).
- **5-Fold Aggregated Oncology Biology (44/48 Cell Lines, 11,758 OOD Groups)**: CellDrift v2 ranks **#1 across 9/9 held-out organs** (beating `Naive Additive` on every organ in `R²_de50 / MSE / Energy`), **12/12 driver-mutation strata** (`KRAS`, `TP53`, `BRAF`, `PIK3CA`, `CDKN2A`, `EGFR` Mut & WT), **7/7 precision-oncology targeted-therapy × mutation contexts** (`MEK/ERK/RAF` on `KRAS/BRAF-Mut`, `PI3K/AKT/mTOR` on `PIK3CA-Mut`, `EGFR/HER2` on `EGFR-Mut`, `CDK` on `CDKN2A-Mut`, `HDAC/DNA-Damage` on `TP53-WT/Mut`), and **24/25 Fine-MOA drug classes** on both `R²_de50` and `PrΔ` ([full biology report](results/baselines_native/plan_a_reports/tahoe_clean3_5fold_biology_report.md)).

### 1.2 `tahoe_rep:split2` — Cross-Plate Biological Replicate (`P6 → P14`, 5,147 Groups) & Experimental Ceiling

Dataset: `Plate 6` (`92` drugs, `48` lines) → independent biological replicate `Plate 14` (`468,572` cells, `5,000` P6-only HVGs; Pancreas/Liver held out).

| Method | Overall (5,147g)<br>`R²_de50 / MSE / PrΔ / Energy` | Hardest: `P6→P14` Unseen Organs (828g)<br>`R²_de50 / MSE / PrΔ / Energy` | Unseen Organs `Top500-PertGenes` vs `P6↔P14` Ceiling<br>`Top-1 ↑ / MRR ↑ / Drug×Line Resid PCC ↑ / Line Sens Sp ↑` |
|---|---|---|---|
| *P6 Experimental Replicate (Ceiling)* | *—* | *—* | *23.8% / 0.3455 / 0.1038 / +0.6304* |
| **CellDrift v2 (Full)** | **0.8835 / 0.0401 / 0.6660 / 0.3055** | **0.8788 / 0.0441 / 0.6146 / 0.3368** | **17.4% / 0.2821 / +0.0620 / +0.6920** |
| CellFlow (inverse PCA) | 0.8688 / 0.0532 / 0.6543 / 0.4813 | 0.8263 / 0.0788 / 0.5196 / 0.6815 | 6.4% / 0.1423 / +0.0334 / -0.0951 |
| CRISP (per-cell FM) | 0.8418 / 0.0695 / 0.6350 / 0.8464 | 0.7892 / 0.1116 / 0.5411 / 0.9077 | 13.9% / 0.2320 / +0.0318 / +0.0500 |
| PRnet (SciPlex Gaussian) | 0.8304 / 0.0817 / 0.5490 / 0.5988 | 0.7914 / 0.1126 / 0.4846 / 0.7599 | 1.8% / 0.0731 / +0.0058 / -0.0380 |
| chemCPA (Lightning mean) | 0.8238 / 0.0916 / 0.5463 / 0.9832 | 0.7807 / 0.1249 / 0.4624 / 1.2226 | 1.2% / 0.0564 / -0.0029 / -0.1819 |
| Squidiff (PCA DDIM-50) | 0.7091 / 0.1759 / 0.4762 / 1.2858 | 0.6910 / 0.2022 / 0.4360 / 1.4426 | 10.9% / 0.2088 / +0.0096 / -0.0696 |
| *Naive Additive (Ref)* | *0.8432 / 0.0667 / 0.5973 / 0.4686* | *0.8516 / 0.0642 / 0.5824 / 0.4717* | *27.5% / 0.4095 / 0.0000 / 0.0000* |

On the uncheatable **`P6 → P14` Unseen Organs** mechanistic benchmark (where `Naive Additive` scores identically **`0.0000`** on both interaction residual and sensitivity ranking), **CellDrift v2** captures **`59.7%`** of the experimental replicate ceiling in double-centered `Drug × Cell-Line` interaction residual (`+0.0620` vs `0.1038`, ~2× next best) and achieves **`Line Sensitivity Sp = +0.6920 / Pr = +0.7034`** (surpassing the single-plate replicate ceiling `0.6304 / 0.6561` via multi-line variance reduction, while all 5 baselines collapse to `-0.18` to `+0.05`). Full analysis: [`tahoe_rep_split2_retrieval_residual.md`](results/baselines_native/plan_a_reports/tahoe_rep_split2_retrieval_residual.md).

### 1.3 `tahoe_crossplate` — Cross-Plate Unseen Drugs (`1.15M` Cells) & True Dual Zero-Shot

Dataset: `P3 + P9 + P12` (`269` training SMILES, dev-only HVGs & dev-only RDKit standardization) → `P6 & P14` (`92` unseen cross-plate drugs × 2 replicate plates; `29` shared Bemis-Murcko scaffold + `60` novel scaffold).

| Method | **TRUE DUAL ZERO-SHOT** (`split_dual_f2`, Unseen Organ + Unseen Drug, 1,656g)<br>`R² ↑ / R²_de50 ↑ / MSE_de ↓ / SignAcc ↑ / Energy ↓ / CovFrob ↓` | `split_newdrug` (8,619g) Mode-Collapse & Centered Retrieval (`Top500`)<br>`Pred Drug-Cos (GT=0.306) / All Top-1 ↑ / Shared-Scaff Top-1 ↑ / MRR ↑` |
|---|---|---|
| **CellDrift v2 (Full)** | **0.9205 / 0.6745 / 0.0776 / 0.818 / 0.4338 / 2.186** | **0.537** / 3.40% / 10.69% / 0.0829 |
| CellFlow (inverse PCA) | 0.7464 / 0.5858 / 0.1118 / 0.553 / 0.8105 / 2.552 | 0.913 *(collapsed)* / 2.48% / 8.50% / 0.0730 |
| chemCPA (Lightning mean) | 0.6071 / 0.5126 / 0.1486 / 0.600 / 1.4150 / 2.999 | 1.000 *(collapsed)* / 1.29% / 2.97% / 0.0564 |
| PRnet (SciPlex Gaussian) | 0.5966 / 0.5076 / 0.1502 / 0.630 / 0.8116 / 3.053 | 0.971 *(collapsed)* / 1.96% / 6.68% / 0.0677 |
| CRISP (per-cell FM) | 0.5480 / 0.4980 / 0.1455 / 0.692 / 1.0262 / 3.357 | 0.653 / **3.84%** / **12.48%** / **0.0879** |
| Squidiff (PCA DDIM-50) | 0.4407 / 0.3609 / 0.2145 / 0.410 / 1.3701 / 2.647 | 0.994 *(collapsed)* / 3.69% / 11.88% / 0.0857 |
| *No-Change Control (Ref)* | *0.9354 / 0.6162 / 0.1132 / 0.000 / 0.5834 / 2.742* | *Drug-Blind Line Mean: `1.000` / `1.11%` / `3.49%` / `0.0564` (raw `PrΔ=0.5378`!)* |

- **True Dual Zero-Shot**: **All 5 upstream baselines fall below `No-Change Control` (`R²_de50 = 0.6162, Energy = 0.5834`)**; **CellDrift v2** is the **ONLY** model to outperform `No-Change` across both Shared Scaffold (`R²_de50 = 0.6583 vs 0.5826`, `MSE = 0.1034 vs 0.1852`, `Energy = 0.5001 vs 0.7415`) and Novel Scaffold (`R²_de50 = 0.6745 vs 0.6233`, `Energy = 0.4052 vs 0.5119`).
- **Unseen-Drug Mode-Collapse Audit (`split_newdrug`)**: A 100% drug-blind cell-line mean alone scores raw `PrΔ = 0.5378, R²_de50 = 0.6435`. Four of 5 baselines suffer severe cross-drug collapse (`Pred Drug-Cos = 0.913–1.000` vs `GT = 0.306`). Once mean-centered across drugs, **CellDrift v2** beats `CellFlow` (`Top-1 3.40% vs 2.48% [+37%]`, `MRR 0.0829 vs 0.0730`), reaching `10.69% / 11.35%` Top-1 on Shared Scaffolds (`3.25×` random), while honestly revealing that on truly Novel Scaffolds (60 drugs), all 6 2D-descriptor models sit near chance (`1.5–2.3%` vs replicate ceiling `21.9%`). Full audit: [`tahoe_crossplate_split_newdrug_specificity.md`](results/baselines_native/plan_a_reports/tahoe_crossplate_split_newdrug_specificity.md).

### 1.4 CellDrift v2 Mechanistic Component Ablations (8 Variants × 3 Tahoe Benchmarks)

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

> \* **Controlled Proof of the PCA-Projection Artifact**: Simply replacing CellDrift's exact-mean anchor with direct 128-PCA reconstruction (`w/o Anchor Residual`) collapses unseen-organ performance (`R²_de50 0.7169 → 0.6110`, `Energy 0.3330 → 0.7412`, `SCVar 0.50 → 0.22`, `Up25 0.2665 → 0.0783`), yet artificially inflates raw `PrΔ` on `split_newdrug` from `0.4506 → 0.6261`—almost identically reproducing `CellFlow`'s `0.6277` batch-projection artifact while degrading `SignAcc` (`0.844 → 0.604`), `Energy` (`0.406 → 0.531`), and `CorrMAE` (`0.063 → 0.159`). Full table: [`celldrift_v2_ablations_s1327.md`](results/baselines_native/plan_a_ablations/celldrift_v2_ablations_s1327.md).

---

## 2. Additional Multi-Domain Benchmarks (NeurIPS PBMC, SciPlex3 Cancer, GBM Patient Tumor)

> **Protocol Upgrade Note**: The tables below reflect the prior `636a305` benchmark suite (archived cleanly in [`results/baselines/`](results/baselines), [`results/gbm/`](results/gbm), [`results/dual_zeroshot/`](results/dual_zeroshot), [`results/k562_drug_screening/`](results/k562_drug_screening), and [`results/pbmc_bench/`](results/pbmc_bench)). These datasets are currently being re-run under the unified **Strict Native 6-Model v2 Protocol** (`CellDrift v2`, `CellFlow`, `CRISP per-cell`, `chemCPA Lightning`, `PRnet`, `Squidiff`) to align 100% of datasets to the same standard as Section 1.

<p align="center">
  <img src="results/figures/fig1_cross_benchmark_overview.png" alt="CellDrift Cross-Benchmark Overview" width="100%"/>
</p>

| Dataset (Macro Avg, `636a305` Suite) | Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | Energy ↓ | SC Var (≈1) | Up25 PrΔ ↑ | Bal50 PrΔ ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NeurIPS 2023 PBMC**<br>*(3 splits, 240K cells, 18,211 genes)* | **CellDrift (Ours)** | **0.9540** | **0.5288** | **0.5837** | 0.6506 | **0.4560** | 0.5584 | 0.3651 | **1.777** | **0.91** | **+0.1811** | **+0.6240** |
| | CellOT | 0.9299 | 0.5157 | 0.5732 | 0.6425 | 0.4873 | **0.6351** | 0.5706 | 2.244 | 0.10 | +0.1021 | +0.5936 |
| | CellFlow (scGPT) | 0.9458 | 0.5043 | 0.5652 | **0.6632** | 0.6064 | 0.6061 | **0.5733** | 2.322 | 0.12 | +0.0528 | +0.5907 |
| | CRISP (Strict) | 0.8671 | 0.4941 | 0.5585 | 0.6177 | 0.5072 | 0.5500 | 0.5175 | 3.102 | 0.03 | +0.1066 | +0.5016 |
| | ChemCPA | 0.9300 | 0.4604 | 0.5282 | 0.6620 | 0.8134 | 0.4505 | 0.4768 | 3.374 | 0.07 | -0.0109 | +0.4308 |
| | Squidiff (DDIM-25) | 0.8857 | 0.4450 | 0.5137 | 0.6512 | 0.7638 | 0.3132 | 0.3022 | 3.545 | 0.05 | +0.0168 | +0.3148 |
| | scDFM (PCA) | 0.9099 | 0.4429 | 0.5149 | 0.6431 | 0.8573 | 0.4153 | 0.4366 | 2.640 | 0.13 | -0.0261 | +0.4033 |
| **SciPlex3 Cancer**<br>*(3 splits, 581K cells, 5,000 HVGs, 188 drugs)* | **CellDrift (Ours)** | **0.9684** | **0.5218** | **0.6665** | **0.8293** | **0.0144** | **0.2936** | 0.1996 | **0.141** | **0.80** | **+0.3034** | **+0.2352** |
| | CellFlow (scGPT) | 0.7152 | 0.4065 | 0.4991 | 0.5197 | 0.0221 | 0.2267 | 0.3043 | 0.347 | 0.09 | -0.0006 | +0.1588 |
| | CellOT | 0.6293 | 0.3932 | 0.4780 | 0.4812 | 0.0234 | 0.2318 | 0.3597 | 0.421 | 0.06 | +0.0012 | +0.1890 |
| | ChemCPA | 0.5624 | 0.3750 | 0.4584 | 0.4549 | 0.0307 | 0.2344 | 0.6756* | 0.529 | 0.00 | -0.0864 | +0.1914 |
| | scDFM (PCA) | 0.4319 | 0.3499 | 0.4126 | 0.4341 | 0.0377 | 0.1322 | 0.2722 | 0.548 | 0.26 | -0.0692 | +0.1470 |
| | Squidiff (DDIM-25) | 0.4139 | 0.3392 | 0.4028 | 0.4258 | 0.0400 | 0.1209 | 0.2375 | 0.760 | 0.11 | -0.0827 | +0.1442 |
| | CRISP (Strict) | 0.0439 | 0.2742 | 0.3035 | 0.3858 | 0.0729 | 0.2075 | **0.6959*** | 1.286 | 0.00 | -0.0038 | +0.1728 |
| **GBM Patient Tumor**<br>*(Slice-Matched: PW034, PW032, 5,000 HVGs; see [full 4-patient audit](results/gbm/gbm_summary.md))* | **CellDrift (Ours)** | **0.8146** | **0.5574** | **0.6579** | **0.8114** | **0.1180** | **+0.3230** | +0.1934 | **0.508** | **0.48** | **+0.3042** | **+0.2528** |
| | CellFlow (scGPT) | 0.7799 | 0.4836 | 0.5947 | 0.7751 | 0.1412 | +0.2329 | +0.0839 | 0.635 | 0.06 | +0.2859 | +0.1636 |
| | scDFM (PCA) | 0.6242 | 0.4346 | 0.5315 | 0.7429 | 0.1466 | +0.2576 | +0.3282 | 0.778 | 0.07 | +0.0812 | +0.2147 |
| | Squidiff (DDIM-25) | 0.5872 | 0.4180 | 0.5177 | 0.7310 | 0.1570 | +0.2086 | +0.3795 | 1.556 | 0.02 | +0.0183 | +0.1846 |
| | ChemCPA | 0.6855 | 0.4067 | 0.5142 | 0.7305 | 0.1559 | +0.2578 | +0.3002 | 1.418 | 0.00 | +0.1250 | +0.2083 |
| | CRISP (Strict) | 0.4917 | 0.2470 | 0.3755 | 0.6305 | 0.1887 | +0.2355 | **+0.5067*** | 2.110 | 0.00 | -0.0113 | +0.1753 |

> \* **Zero-Anchored Downregulation Artifact on Official DEGs**: Because official `rank_genes_groups_cov` Top-50 DEGs on SciPlex3/NeurIPS/GBM are heavily dominated by downregulated genes, `Drug-Blind 0.5x` artificially achieves `Sp_de50 = 0.8191` on SciPlex3 while scoring `Up25 PrΔ = -0.4219`.

### 2.1 Specialized Analyses (`636a305` Archive — Pending v2 Alignment)

- **SciPlex3 Dual Zero-Shot (`split_drugs/2/3`) & K562 CML GSEA Drug Screening Audit**: [`results/dual_zeroshot/dual_zeroshot_summary.md`](results/dual_zeroshot/dual_zeroshot_summary.md) · [`results/k562_drug_screening/k562_gsea_summary.md`](results/k562_drug_screening/k562_gsea_summary.md)
- **Cross-Platform Zero-Shot Transfer on PBMC-Bench (9 Sequencing Technologies, Zero Retraining)**: [`results/pbmc_bench/pbmc_bench_summary.md`](results/pbmc_bench/pbmc_bench_summary.md)
- **Robustness, Wilcoxon Significance, Gene-Gene Co-Expression, Dose-Response Diagnostic & Compute Efficiency**: [`results/icml_analyses/icml_analyses_report.md`](results/icml_analyses/icml_analyses_report.md)
- **Legacy Single-Plate Tahoe-100M Plate 3 Archive**: [`results/tahoe_plate3/tahoe_summary.md`](results/tahoe_plate3/tahoe_summary.md) · [`results/tahoe_plate3/tahoe_specialized_analyses.md`](results/tahoe_plate3/tahoe_specialized_analyses.md)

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
│   ├── data.py               # Dataset presets (tahoe_clean3/rep/crossplate, neurips, sciplex3, gbm), ECFP4/FCFP4, StrictZeroShotSampler
│   ├── trainer.py            # Two-stage decoupled trainer (zero loss-weight hyperparameters)
│   ├── metrics.py            # GPU PerturbationEvaluator + CleanDEGAuditor
│   └── utils.py              # Seeding, JSON I/O, summary table formatter
├── scripts/
│   ├── prepare_tahoe_plan_a.py       # Multi-plate Tahoe-100M Plan A dataset builder (clean3, rep, crossplate) + scGPT extractor
│   ├── fairness_audit/               # Strict native 6-model runners (CellDrift v2, CellFlow, CRISP, chemCPA, PRnet, Squidiff)
│   │   ├── protocol.py               # Deterministic split_sha256 contract & zero-leakage verifier
│   │   ├── eval_celldrift_and_refs_v2.py
│   │   ├── train_cellflow_v2.py / run_cellflow_v2.py
│   │   ├── run_crisp_v2.py / run_chemcpa_v2.py / run_prnet_v2.py / run_squidiff_v2.py
│   │   ├── run_celldrift_ablations.py
│   │   ├── build_audit_tables.py     # Strict cohort-matched aggregator -> matched_s<seed>.csv
│   │   ├── analyze_tahoe_plan_a.py / analyze_tahoe_biology.py / analyze_tahoe_retrieval.py / analyze_tahoe_newdrug_specificity.py
│   │   └── run_k562_gsea_v2.py / run_specialized_v2.py
│   ├── train.py / run_benchmark.py / run_ablations.py / generate_paper_figures.py
│   └── baseline/                     # Legacy 636a305 runners & shared utilities
├── results/
│   ├── baselines_native/             # Strict native 6-model verified JSONs, matched_s1327.csv, plan_a_reports/, plan_a_ablations/
│   ├── figures/                      # Publication 300 DPI PNG + vector PDF figures
│   ├── baselines/ / gbm/ / dual_zeroshot/ / k562_drug_screening/ / pbmc_bench/ / tahoe_plate3/ / icml_analyses/ / ablations/ / runs/
├── tests/
│   └── test_celldrift.py             # Unit tests for exact-mean invariance, manifold gating, and gradient decoupling
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Installation & Unit Tests

```bash
git clone https://github.com/Yhaokaf/CellDrift.git
cd CellDrift
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### 2. Run CellDrift v2 & Strict Native Benchmarks

```bash
# Train & evaluate CellDrift v2 + non-learned reference baselines under split_sha256 contract
python scripts/fairness_audit/eval_celldrift_and_refs_v2.py \
  --datasets tahoe_clean3 --splits split split2 split3 split4 split5 \
  --seed 1327 --train-missing-celldrift

# Run strict native upstream baselines (example: tahoe_clean3 split2)
python scripts/fairness_audit/run_crisp_v2.py    --dataset tahoe_clean3 --split split2 --seed 1327
python scripts/fairness_audit/run_chemcpa_v2.py  --dataset tahoe_clean3 --split split2 --seed 1327
python scripts/fairness_audit/run_prnet_v2.py    --dataset tahoe_clean3 --split split2 --seed 1327
python scripts/fairness_audit/run_squidiff_v2.py --dataset tahoe_clean3 --split split2 --seed 1327
# CellFlow (JAX env -> score in concert env):
#   python scripts/fairness_audit/train_cellflow_v2.py --dataset tahoe_clean3 --split split2 --seed 1327
#   python scripts/fairness_audit/run_cellflow_v2.py   --dataset tahoe_clean3 --split split2 --seed 1327

# Build cohort-matched comparison table
python scripts/fairness_audit/build_audit_tables.py --seed 1327
```

---

## License

Released under the [MIT License](LICENSE).
