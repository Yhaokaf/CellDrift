# PertLift v3 vs. Baselines — Unified Strict Native Benchmark Comparison Tables (Paper-Ready)

> **100% Apples-to-Apples Protocol (`seed=1327`, `split_sha256`-verified zero leakage):**
> Every learned model below — **PertLift v3 (Ours)**, **PertLift v2**, and all **7 unmodified upstream baselines** (`scGen`, `CellOT`, `CellFlow`, `CRISP`, `PRnet`, `chemCPA`, `Squidiff`) plus non-learned references (`Naive Additive`, `No-Change Control`) — is evaluated on the **exact same OOD splits and cohorts** using the **identical `CleanDEGAuditor` GPU evaluator**.
> - **PertLift v3** uses frozen v2 checkpoints + **Version I Output-Space Reliability Shrinkage** calibrated strictly via zero-leakage Nested LOCO (`A5_factorized` for $K_{\mathrm{ctx}}\ge 4$, automatic fallback to 3-param `A3_dual_distance` for $K_{\mathrm{ctx}}\le 3$ on `SciPlex3`/`GBM`) + **Zero-Retraining `flow_exact_mean_recal`**.
> - Canonical source CSVs: [`results/baselines_native/matched_s1327.csv`](../baselines_native/matched_s1327.csv) (221 baseline/v2 runs) and [`tables/pertlift_v3_vs_baselines_unified.csv`](tables/pertlift_v3_vs_baselines_unified.csv) (18 PertLift v3 runs).
> - Copy-pasteable ICML LaTeX `booktabs` source: [`benchmark_tables.tex`](benchmark_tables.tex).
> - **Bold** = best learned model; <u>underline</u> = second best learned model. (`scGen` and `CellOT` have no chemical encoder and are `N/A` on unseen-drug splits.)

---

## Table B1: Tahoe-100M Cross-Organ 5-Fold Leave-Organ-Out (`tahoe_clean3`, 9 Organs, 11,758 OOD Conditions, 5-Fold Macro Avg)

| Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de50 ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | CovFrob ↓ | Up25 PrΔ ↑ | Bal50 PrΔ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PertLift v3 (Ours)** | <u>0.8857</u> | **0.7111** | **0.8121** | **0.9264** | **0.0524** | **0.6945** | **0.5353** | **0.867** | <u>5.94</u> | **0.3098** | 0.44 | **2.269** | **0.2896** | **0.5718** |
| PertLift v2 | **0.9020** | <u>0.6878</u> | <u>0.7936</u> | <u>0.9255</u> | <u>0.0583</u> | <u>0.6702</u> | 0.4973 | <u>0.827</u> | 6.33 | <u>0.3386</u> | <u>0.48</u> | <u>2.324</u> | <u>0.2890</u> | <u>0.5688</u> |
| scGen (official VAE) | 0.7629 | 0.5718 | 0.6579 | 0.8075 | 0.1018 | 0.4820 | 0.4428 | 0.592 | **5.90** | 0.8410 | 0.16 | 2.761 | 0.0497 | 0.4322 |
| CellOT (AE-50 ICNN) | 0.7261 | 0.5567 | 0.6365 | 0.7852 | 0.1037 | 0.4702 | 0.4306 | 0.597 | 6.04 | 0.8297 | 0.18 | 2.745 | 0.0286 | 0.4230 |
| CellFlow (inverse PCA) | 0.7237 | 0.5416 | 0.6201 | 0.7734 | 0.1116 | 0.4357 | 0.4007 | 0.581 | 6.47 | 0.7889 | 0.25 | 2.696 | 0.0237 | 0.3930 |
| CRISP (per-cell FM) | 0.4699 | 0.4916 | 0.5253 | 0.7033 | 0.1331 | 0.4916 | <u>0.5137</u> | 0.741 | 8.04 | 1.0057 | 0.31 | 3.748 | 0.0646 | 0.4439 |
| PRnet (SciPlex Gaussian) | 0.5848 | 0.4602 | 0.5199 | 0.6911 | 0.1544 | 0.3712 | 0.3762 | 0.603 | 12.38 | 0.8446 | **0.98** | 3.361 | -0.0521 | 0.3734 |
| chemCPA (Lightning) | 0.5940 | 0.4598 | 0.5199 | 0.6955 | 0.1551 | 0.3639 | 0.3608 | 0.580 | 7.81 | 1.4329 | 0.11 | 3.140 | -0.0453 | 0.3693 |
| Squidiff (PCA DDIM-50) | 0.3283 | 0.3560 | 0.3768 | 0.6199 | 0.2085 | 0.3309 | 0.3231 | 0.442 | 9.24 | 1.3171 | 0.30 | 2.798 | -0.0213 | 0.3377 |
| *Naive Additive (Ref)* | *0.9283* | *0.6060* | *0.7187* | *0.9201* | *0.0935* | *0.6657* | *0.4831* | *0.705* | *10.35* | *0.5266* | *0.92* | *3.026* | *0.3347* | *0.5863* |
| *No-Change Control (Ref)* | *0.9131* | *0.5441* | *0.6610* | *0.8804* | *0.1345* | *0.0000* | *0.0000* | *0.000* | *11.78* | *0.6668* | *0.93* | *3.225* | *0.0000* | *0.0000* |

*Highlight:* **PertLift v3** outperforms PertLift v2 on every DE50 & distribution metric (`R²_de50 +2.33 pts`, `MSE_de50 -10.1%`, `PrΔ_de50 +2.43 pts`, `Sp_de50 +3.80 pts` surpassing `CRISP` for #1 overall, `SignAcc +4.0 pts`, `Sinkhorn -0.39`, `Energy -8.5%`, `CovFrob -0.055`), and leads the strongest external baseline (`scGen`) by **`+13.93 pts R²_de50`**, **`-48.5% MSE_de50`**, **`+21.25 pts PrΔ_de50`**, and **`-63.2% Energy`**.

---

## Table B2: Tahoe-100M Cross-Plate Biological Replicate (`tahoe_rep:split2`, `P6 → P14`)

### (a) Hardest Regime: Cross-Plate + Unseen Organs (`P6 → P14`, 9 Unseen Lines, 828 Conditions)

| Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de50 ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Energy ↓ | CovFrob ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PertLift v3 (Ours)** | <u>0.9126</u> | **0.8836** | **0.9176** | **0.9716** | **0.0427** | **0.6282** | <u>0.4608</u> | **0.817** | **0.3242** | **1.704** |
| PertLift v2 | **0.9234** | <u>0.8788</u> | <u>0.9141</u> | <u>0.9713</u> | <u>0.0441</u> | <u>0.6146</u> | 0.4364 | <u>0.774</u> | <u>0.3368</u> | <u>1.760</u> |
| scGen (official VAE) | 0.8175 | 0.8440 | 0.8645 | 0.9298 | 0.0693 | 0.5713 | 0.4416 | 0.565 | 0.7338 | 2.145 |
| CellFlow (inverse PCA) | 0.7852 | 0.8263 | 0.8448 | 0.9170 | 0.0788 | 0.5196 | 0.4034 | 0.564 | 0.6815 | 2.078 |
| CellOT (AE-50 ICNN) | 0.7611 | 0.8244 | 0.8397 | 0.9147 | 0.0826 | 0.5209 | 0.4230 | 0.558 | 0.7936 | 2.129 |
| PRnet (SciPlex Gaussian) | 0.6706 | 0.7914 | 0.7951 | 0.8855 | 0.1126 | 0.4846 | 0.3994 | 0.619 | 0.7599 | 2.817 |
| CRISP (per-cell FM) | 0.6016 | 0.7892 | 0.7786 | 0.8831 | 0.1116 | 0.5411 | **0.4842** | 0.697 | 0.9077 | 3.075 |
| chemCPA (Lightning) | 0.6711 | 0.7807 | 0.7838 | 0.8764 | 0.1249 | 0.4624 | 0.3861 | 0.598 | 1.2226 | 2.405 |
| Squidiff (PCA DDIM-50) | 0.5037 | 0.6910 | 0.6802 | 0.8440 | 0.2022 | 0.4360 | 0.3538 | 0.409 | 1.4426 | 2.196 |
| *Naive Additive (Ref)* | *0.9546* | *0.8516* | *0.8923* | *0.9686* | *0.0642* | *0.5824* | *0.4206* | *0.691* | *0.4717* | *2.261* |
| *No-Change Control (Ref)* | *0.9477* | *0.8260* | *0.8690* | *0.9516* | *0.0976* | *0.0000* | *0.0000* | *0.000* | *0.6002* | *2.425* |

### (b) Overall OOD (`tahoe_rep:split2`, All 5,147 Conditions: P6 Unseen + P14 Seen + P14 Unseen)

| Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de50 ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | CovFrob ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PertLift v3 (Ours)** | <u>0.9106</u> | **0.8891** | **0.9203** | **0.9725** | **0.0385** | **0.6792** | <u>0.5253</u> | **0.843** | 4.12 | **0.2941** | 0.42 | **1.715** |
| PertLift v2 | **0.9242** | <u>0.8835</u> | <u>0.9167</u> | <u>0.9724</u> | <u>0.0401</u> | <u>0.6660</u> | 0.5012 | 0.807 | 4.32 | <u>0.3055</u> | <u>0.47</u> | <u>1.754</u> |
| scGen (official VAE) | 0.9092 | 0.8682 | 0.8994 | 0.9568 | 0.0539 | 0.6541 | 0.4679 | 0.669 | **3.59** | 0.5843 | 0.17 | 2.136 |
| CellFlow (inverse PCA) | 0.8932 | 0.8688 | 0.8974 | 0.9533 | 0.0532 | 0.6543 | 0.4653 | 0.660 | 3.85 | 0.4813 | 0.27 | 2.065 |
| CellOT (AE-50 ICNN) | 0.8856 | 0.8664 | 0.8937 | 0.9520 | 0.0547 | 0.6407 | 0.4455 | 0.657 | <u>3.67</u> | 0.5724 | 0.19 | 2.104 |
| CRISP (per-cell FM) | 0.7491 | 0.8418 | 0.8497 | 0.9343 | 0.0695 | 0.6350 | **0.5432** | <u>0.820</u> | 4.86 | 0.8464 | 0.25 | 2.694 |
| PRnet (SciPlex Gaussian) | 0.7940 | 0.8304 | 0.8508 | 0.9211 | 0.0817 | 0.5490 | 0.3999 | 0.691 | 8.78 | 0.5988 | **0.98** | 2.609 |
| chemCPA (Lightning) | 0.7971 | 0.8238 | 0.8444 | 0.9146 | 0.0916 | 0.5463 | 0.3921 | 0.681 | 4.99 | 0.9832 | 0.13 | 2.449 |
| Squidiff (PCA DDIM-50) | 0.5728 | 0.7091 | 0.7067 | 0.8708 | 0.1759 | 0.4762 | 0.3327 | 0.402 | 7.20 | 1.2858 | 0.30 | 2.178 |
| *Naive Additive (Ref)* | *0.9524* | *0.8432* | *0.8815* | *0.9674* | *0.0667* | *0.5973* | *0.4411* | *0.695* | *7.55* | *0.4686* | *0.92* | *2.319* |
| *No-Change Control (Ref)* | *0.9448* | *0.8165* | *0.8564* | *0.9507* | *0.0994* | *0.0000* | *0.0000* | *0.000* | *8.64* | *0.5992* | *0.93* | *2.477* |

---

## Table B3: Tahoe-100M Unseen Compounds & True Dual Zero-Shot (`tahoe_crossplate`, 1.15M Cells; `scGen`/`CellOT` `N/A`)

### (a) True Dual Zero-Shot (`split_dual_f2`, Unseen Organ + Unseen Drug, 1,656 Conditions) & Overall `split_dual_f2` (11,074 Conditions)

| Method | **TRUE DUAL ZERO-SHOT (1,656g: Unseen Organ + Unseen Drug)**<br>R²_de50 ↑ / R²_de100 ↑ / PCC_de50 ↑ / MSE_de50 ↓ / PrΔ ↑ / SignAcc ↑ / Energy ↓ / CovFrob ↓ | **Overall `split_dual_f2` (11,074g)**<br>R²_de50 ↑ / MSE_de50 ↓ / PrΔ ↑ / Sinkhorn ↓ / Energy ↓ / CovFrob ↓ |
|---|---|---|
| **PertLift v3 (Ours)** | **0.6766** / **0.7747** / **0.9200** / **0.0764** / <u>0.3912</u> / <u>0.813</u> / **0.4297** / **2.166** | **0.6998** / **0.0634** / <u>0.5038</u> / <u>6.06</u> / **0.3760** / **2.132** |
| PertLift v2 | <u>0.6745</u> / <u>0.7746</u> / **0.9200** / <u>0.0776</u> / 0.3854 / **0.818** / <u>0.4338</u> / <u>2.186</u> | <u>0.6918</u> / <u>0.0664</u> / 0.4913 / 6.32 / <u>0.3881</u> / <u>2.158</u> |
| CellFlow (inverse PCA) | 0.5858 / 0.6590 / 0.7930 / 0.1118 / **0.4463** / 0.553 / 0.8105 / 2.552 | 0.6618 / 0.0866 / **0.5365** / **5.45** / 0.6239 / 2.506 |
| chemCPA (Lightning) | 0.5126 / 0.5660 / 0.7202 / 0.1486 / 0.3848 / 0.600 / 1.4150 / 2.999 | 0.6140 / 0.1128 / 0.4400 / 6.39 / 1.1726 / 2.984 |
| PRnet (SciPlex Gaussian) | 0.5076 / 0.5618 / 0.7140 / 0.1502 / 0.3822 / 0.630 / 0.8116 / 3.053 | 0.6068 / 0.1134 / 0.4302 / 10.65 / 0.6617 / 2.993 |
| CRISP (per-cell FM) | 0.4980 / 0.5387 / 0.7126 / 0.1455 / 0.3836 / 0.692 / 1.0262 / 3.357 | 0.6254 / 0.0945 / 0.4689 / 6.19 / 0.9417 / 3.055 |
| Squidiff (PCA DDIM-50) | 0.3609 / 0.3994 / 0.6249 / 0.2145 / 0.2297 / 0.410 / 1.3701 / 2.647 | 0.4144 / 0.1872 / 0.2385 / 8.26 / 1.2301 / 2.587 |
| *No-Change Control (Ref)* | *0.6162 / 0.7315 / 0.8976 / 0.1132 / 0.0000 / 0.000 / 0.5834 / 2.742* | *0.6062 / 0.1131 / 0.0000 / 10.19 / 0.5932 / 2.835* |

*(Additionally on `split_dual_f2` Unseen Organ + Seen Drug [2,455g], PertLift v3 raises `R²_de50` `0.7572 → 0.7743`, lowers `MSE_de50` `0.0597 → 0.0544` [-8.9%], and lowers `Energy` `0.3233 → 0.3010`.)*

### (b) Cross-Plate Unseen Drugs on Seen Contexts (`split_newdrug`, 8,619 Conditions)

| Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de50 ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | CovFrob ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PertLift v3 (Ours)** | 0.9065 | <u>0.6813</u> | <u>0.7790</u> | **0.9266** | <u>0.0653</u> | 0.4628 | 0.3819 | 0.838 | 5.80 | **0.3912** | 0.55 | **1.999** |
| PertLift v2 | <u>0.9174</u> | 0.6740 | 0.7754 | 0.9255 | 0.0698 | 0.4506 | 0.3570 | <u>0.844</u> | 6.08 | <u>0.4062</u> | <u>0.59</u> | <u>2.032</u> |
| CellFlow (inverse PCA) | **0.9242** | **0.7152** | **0.8129** | <u>0.9258</u> | **0.0625** | **0.6277**\* | <u>0.4605</u> | 0.663 | **4.53** | 0.4957 | 0.27 | 2.345 |
| CRISP (per-cell FM) | 0.7755 | 0.6716 | 0.7344 | 0.9003 | 0.0663 | 0.4939 | **0.5568** | **0.884** | <u>4.93</u> | 0.9273 | 0.20 | 2.732 |
| PRnet (SciPlex Gaussian) | 0.7823 | 0.6522 | 0.7323 | 0.8490 | 0.0827 | <u>0.4948</u> | 0.4009 | 0.680 | 9.74 | 0.5612 | **1.00** | 2.863 |
| chemCPA (Lightning) | 0.7592 | 0.6311 | 0.7096 | 0.8338 | 0.0901 | 0.4806 | 0.4062 | 0.677 | 5.57 | 1.0998 | 0.10 | 2.835 |
| Squidiff (PCA DDIM-50) | 0.5548 | 0.5049 | 0.5477 | 0.7598 | 0.1313 | 0.4756 | 0.3834 | 0.477 | 6.50 | 0.9342 | 0.30 | 2.411 |
| *No-Change Control (Ref)* | *0.9336* | *0.6035* | *0.7210* | *0.9046* | *0.1052* | *0.0000* | *0.0000* | *0.000* | *9.51* | *0.5782* | *0.94* | *2.670* |

*\*Note: As documented in the mode-collapse audit, `CellFlow` exhibits cross-drug mode collapse (`Pred Drug-Cos = 0.913` vs. `GT = 0.306`), whereas `PertLift` preserves drug specificity (`0.537`) and leads all models in `PCC_de50`, `Energy`, and `CovFrob`.*

---

## Table B4: Cross-Domain Generalization — SciPlex3 Cancer, NeurIPS 2023 PBMC & GBM Primary Patient Tumor

| Benchmark (Macro Avg) | Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de50 ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | CovFrob ↓ | Up25 PrΔ ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SciPlex3 Standard**<br>*(3 splits, 581K cells, 188 drugs, 4 doses; $K_{\mathrm{ctx}}=2 \to$ `A3`)* | **PertLift v3 (Ours)** | <u>0.9656</u> | **0.5240** | **0.6684** | <u>0.8243</u> | 0.0145 | <u>0.2971</u> | 0.2364 | 0.681 | 0.99 | <u>0.1426</u> | **0.85** | **0.321** | **0.3130** |
| | PertLift v2 | **0.9681** | <u>0.5234</u> | <u>0.6677</u> | **0.8306** | <u>0.0143</u> | 0.2960 | 0.2203 | 0.640 | 1.00 | **0.1411** | 0.78 | <u>0.323</u> | <u>0.3051</u> |
| | scGen (official VAE) | 0.8468 | 0.5046 | 0.6146 | 0.6267 | **0.0118** | **0.3232** | 0.2776 | 0.551 | **0.72** | 0.2409 | 0.07 | 0.418 | 0.1343 |
| | CellFlow (inverse PCA) | 0.7154 | 0.4117 | 0.5043 | 0.5138 | 0.0199 | 0.2273 | 0.2875 | 0.509 | <u>0.96</u> | 0.3242 | 0.10 | 0.399 | -0.0059 |
| | CellOT (AE-50 ICNN) | 0.5813 | 0.3824 | 0.4636 | 0.4740 | 0.0260 | 0.2030 | 0.3244 | 0.511 | 1.18 | 0.5229 | 0.04 | 0.485 | -0.0536 |
| | chemCPA (Lightning) | 0.5076 | 0.3736 | 0.4492 | 0.4683 | 0.0312 | 0.2075 | <u>0.4477</u> | <u>0.717</u> | 1.36 | 0.5886 | 0.03 | 0.555 | -0.0176 |
| | PRnet (SciPlex Gaussian) | 0.4598 | 0.3517 | 0.4188 | 0.4348 | 0.0383 | 0.1653 | 0.4392 | 0.685 | 1.73 | 0.5235 | **0.85** | 0.524 | -0.0119 |
| | CRISP (per-cell FM) | 0.0949 | 0.3205 | 0.3606 | 0.4108 | 0.0495 | 0.2201 | **0.6209** | **0.817** | 2.11 | 0.8482 | 0.00 | 0.971 | 0.0058 |
| | Squidiff (PCA DDIM-50) | 0.3017 | 0.3119 | 0.3710 | 0.4048 | 0.0512 | 0.0740 | 0.2285 | 0.385 | 1.92 | 0.7004 | 0.25 | 0.545 | -0.1482 |
| | *No-Change Control (Ref)* | *0.9710* | *0.5142* | *0.6646* | *0.8896* | *0.0179* | *0.0000* | *0.0000* | *0.000* | *1.19* | *0.1545* | *0.98* | *0.343* | *0.0000* |
| **NeurIPS 2023 PBMC**<br>*(3 splits, 240K cells, 18,211 genes; $K_{\mathrm{ctx}}=5 \to$ `A5`)* | **PertLift v3 (Ours)** | 0.9504 | **0.5274** | <u>0.5821</u> | 0.6421 | 0.4618 | 0.5412 | 0.3578 | 0.723 | 50.36 | **1.7375** | <u>0.89</u> | 16.754 | <u>0.1485</u> |
| | PertLift v2 | **0.9513** | <u>0.5273</u> | **0.5827** | 0.6479 | 0.4491 | 0.5351 | 0.3502 | 0.683 | 50.86 | <u>1.7484</u> | **0.90** | 16.702 | **0.1543** |
| | CellOT (AE-50 ICNN) | 0.9404 | 0.5217 | 0.5811 | 0.6338 | <u>0.4427</u> | **0.6706** | **0.5981** | 0.717 | **29.84** | 2.1446 | 0.10 | **12.156** | 0.1297 |
| | CRISP (per-cell FM) | 0.9044 | 0.5187 | 0.5795 | 0.6298 | **0.3875** | 0.6297 | <u>0.5820</u> | **0.766** | <u>31.11</u> | 2.4526 | 0.07 | <u>13.052</u> | 0.1325 |
| | scGen (official VAE) | <u>0.9506</u> | 0.5149 | 0.5779 | **0.6659** | 0.4833 | <u>0.6331</u> | 0.5744 | 0.684 | 31.60 | 2.2239 | 0.09 | 13.378 | 0.0813 |
| | CellFlow (inverse PCA) | 0.9126 | 0.4736 | 0.5371 | 0.6505 | 0.7828 | 0.4997 | 0.4602 | 0.521 | 48.67 | 2.2403 | 0.25 | 35.735 | 0.0353 |
| | chemCPA (Lightning) | 0.9149 | 0.4411 | 0.5173 | <u>0.6543</u> | 0.8365 | 0.4232 | 0.4502 | 0.663 | 43.30 | 3.5514 | 0.05 | 14.810 | -0.0170 |
| | Squidiff (PCA DDIM-50) | 0.8338 | 0.3697 | 0.4458 | 0.6366 | 1.2917 | -0.0070 | 0.0736 | 0.378 | 52.84 | 3.6685 | 0.13 | 16.126 | 0.0028 |
| | PRnet (SciPlex Gaussian) | 0.7499 | 0.3182 | 0.3873 | 0.6002 | 2.2077 | 0.2307 | 0.3480 | <u>0.738</u> | 107.53 | 4.1449 | <u>0.89</u> | 25.516 | -0.0497 |
| | *No-Change Control (Ref)* | *0.9549* | *0.4291* | *0.5101* | *0.6781* | *0.9738* | *0.0000* | *0.0000* | *0.000* | *79.83* | *2.4982* | *0.99* | *26.073* | *0.0000* |
| **GBM Primary Tumor**<br>*(Slice-Matched `PW034/PW032`, $n{=}4$; tiny sample caveat)* | **PertLift v3 (Ours)** | 0.7791 | <u>0.5649</u> | 0.6252 | <u>0.8026</u> | <u>0.1126</u> | 0.3085 | 0.2933 | 0.640 | 8.28 | <u>0.4962</u> | <u>0.52</u> | **3.492** | <u>0.2282</u> |
| | PertLift v2 | <u>0.8283</u> | **0.5909** | **0.6701** | **0.8101** | **0.1088** | **0.3995** | 0.2674 | 0.635 | 8.50 | **0.4871** | 0.51 | 3.851 | **0.3526** |
| | scGen (official VAE) | **0.8335** | 0.5631 | <u>0.6541</u> | 0.7763 | 0.1205 | 0.2298 | 0.3138 | 0.710 | **7.43** | 0.6578 | 0.08 | <u>3.696</u> | 0.0709 |
| | CellOT (AE-50 ICNN) | 0.7713 | 0.5405 | 0.6327 | 0.7625 | 0.1226 | 0.2628 | 0.3671 | 0.700 | <u>7.53</u> | 0.8759 | 0.11 | 3.721 | 0.0698 |
| | PRnet (SciPlex Gaussian) | 0.7339 | 0.5183 | 0.6219 | 0.7681 | 0.1261 | 0.2998 | <u>0.4351</u> | <u>0.735</u> | 11.64 | 0.6864 | **1.12** | 4.171 | 0.1045 |
| | CellFlow (inverse PCA) | 0.8114 | 0.5033 | 0.6074 | 0.7683 | 0.1336 | 0.1414 | 0.0349 | 0.595 | 8.63 | 0.5934 | 0.07 | 4.207 | 0.2054 |
| | CRISP (per-cell FM) | 0.6722 | 0.4861 | 0.5859 | 0.7628 | 0.1277 | <u>0.3419</u> | **0.4927** | **0.775** | 9.30 | 1.1827 | 0.00 | 4.670 | 0.1131 |
| | chemCPA (Lightning) | 0.6907 | 0.4046 | 0.5286 | 0.7289 | 0.1536 | 0.2395 | 0.3455 | 0.695 | 9.32 | 1.3989 | 0.00 | 3.922 | 0.1198 |
| | Squidiff (PCA DDIM-50) | 0.2745 | 0.1302 | 0.2359 | 0.6290 | 0.2311 | 0.0554 | 0.1140 | 0.570 | 11.46 | 1.2548 | 0.06 | 3.796 | -0.0810 |
| | *No-Change Control (Ref)* | *0.8619* | *0.5280* | *0.6504* | *0.7633* | *0.1230* | *0.0000* | *0.0000* | *0.000* | *9.62* | *0.5058* | *0.81* | *4.367* | *0.0000* |

*(Notes: On **SciPlex3 Dual Zero-Shot** [`split_drugs/2/3`, where inner LOCO calibration was not built], PertLift v2 remains the only learned model beating No-Change Control in `R²_de50 = 0.4498` [vs. `CellFlow 0.4203`] and `Energy = 0.6568` [vs. `CellFlow 0.6840`]. On **GBM All 4 Patients** [`n=6` total OOD groups], PertLift v3 reaches `R²_de50 = 0.4389, MSE = 0.1757, CovFrob = 5.407` vs. PertLift v2 `0.4838 / 0.1619 / 5.461`, reflecting GBM's extreme small-sample boundary where only 3 donors exist in outer train.)*
