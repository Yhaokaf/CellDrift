# ICML Readiness Supplementary Analyses

Comprehensive sensitivity, statistical significance, single-cell co-expression covariance fidelity, 4-dose pharmacological monotonicity, and compute efficiency verification.

## 1. Hyperparameter Sensitivity Analysis

### 1A. Manifold Gate Temperature $\tau$ (Zero Retraining, Tahoe 3-Split Macro Avg & NeurIPS)

| Dataset | $\tau$ | Mean $\alpha(e_0)$ | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | SC Var |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tahoe-100M (3-split) | 0 | 1.000 | 0.8679 | 0.1125 | 0.7098 | 0.400 | 0.61 |
| Tahoe-100M (3-split) | 5 | 0.909 | 0.8717 | 0.1090 | 0.7200 | 0.389 | 0.61 |
| Tahoe-100M (3-split) | 10 | 0.828 | 0.8745 | 0.1063 | 0.7272 | 0.382 | 0.61 |
| Tahoe-100M (3-split) | 15 | 0.755 | 0.8766 | 0.1043 | 0.7323 | 0.376 | 0.61 |
| Tahoe-100M (3-split) | 25 **(Default)** | 0.631 | 0.8793 | 0.1018 | 0.7382 | 0.369 | 0.61 |
| Tahoe-100M (3-split) | 40 | 0.487 | 0.8813 | 0.0998 | 0.7414 | 0.364 | 0.60 |
| Tahoe-100M (3-split) | 60 | 0.351 | 0.8823 | 0.0989 | 0.7417 | 0.362 | 0.60 |
| Tahoe-100M (3-split) | 100 | 0.190 | 0.8827 | 0.0986 | 0.7395 | 0.363 | 0.61 |
| NeurIPS (split+split2) | 0 | 1.000 | 0.5619 | 0.5431 | 0.5540 | 1.986 | 0.92 |
| NeurIPS (split+split2) | 5 | 0.800 | 0.5625 | 0.5388 | 0.5541 | 1.979 | 0.92 |
| NeurIPS (split+split2) | 10 | 0.661 | 0.5630 | 0.5356 | 0.5539 | 1.974 | 0.92 |
| NeurIPS (split+split2) | 15 | 0.562 | 0.5633 | 0.5331 | 0.5534 | 1.971 | 0.92 |
| NeurIPS (split+split2) | 25 **(Default)** | 0.434 | 0.5638 | 0.5301 | 0.5522 | 1.966 | 0.92 |
| NeurIPS (split+split2) | 40 | 0.329 | 0.5641 | 0.5286 | 0.5505 | 1.964 | 0.92 |
| NeurIPS (split+split2) | 60 | 0.251 | 0.5641 | 0.5302 | 0.5484 | 1.965 | 0.92 |
| NeurIPS (split+split2) | 100 | 0.165 | 0.5634 | 0.5379 | 0.5454 | 1.974 | 0.92 |

### 1B. Subspace Midpoint ODE Steps $K$ & Inference Latency (Zero Retraining)

| Dataset:Split | ODE Steps $K$ | Latency (ms / 1K cells) ↓ | R² ↑ | R²_de50 ↑ | MSE_de ↓ | Energy ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `neurips:split2` | 0 | 2.80 | 0.9762 | 0.9060 | 0.3612 | 0.654 |
| `neurips:split2` | 1 | 4.70 | 0.9768 | 0.9083 | 0.3110 | 0.606 |
| `neurips:split2` | 2 | 6.22 | 0.9767 | 0.9095 | 0.3062 | 0.603 |
| `neurips:split2` | 4 **(Default)** | 9.42 | 0.9767 | 0.9095 | 0.3056 | 0.602 |
| `neurips:split2` | 8 | 23.05 | 0.9767 | 0.9095 | 0.3054 | 0.602 |
| `neurips:split2` | 16 | 44.36 | 0.9767 | 0.9096 | 0.3053 | 0.602 |
| `tahoe_plate3:split` | 0 | 7.01 | 0.8610 | 0.9021 | 0.0843 | 0.337 |
| `tahoe_plate3:split` | 1 | 9.01 | 0.8870 | 0.8884 | 0.0966 | 0.367 |
| `tahoe_plate3:split` | 2 | 10.59 | 0.8845 | 0.8913 | 0.0936 | 0.355 |
| `tahoe_plate3:split` | 4 **(Default)** | 17.65 | 0.8841 | 0.8916 | 0.0933 | 0.355 |
| `tahoe_plate3:split` | 8 | 24.08 | 0.8840 | 0.8917 | 0.0932 | 0.355 |
| `tahoe_plate3:split` | 16 | 49.65 | 0.8840 | 0.8917 | 0.0932 | 0.355 |

### 1C. Strict Train-Only PCA Subspace Rank $r$

| Dataset:Split | PCA Rank $r$ | Params (M) | Train Time (s) | R² ↑ | R²_de50 ↑ | MSE_de ↓ | Energy ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `neurips:split2` | 32 | 15.08 | 160.2 | 0.9766 | 0.9075 | 0.3242 | 0.642 |
| `neurips:split2` | 64 | 15.11 | 161.6 | 0.9767 | 0.9085 | 0.3202 | 0.628 |
| `neurips:split2` | 128 **(Default)** | 15.16 | 180.9 | 0.9768 | 0.9091 | 0.3075 | 0.603 |
| `neurips:split2` | 256 | 15.26 | 185.6 | 0.9763 | 0.9066 | 0.3058 | 0.595 |
| `tahoe_plate3:split` | 32 | 4.90 | 134.1 | 0.8782 | 0.8941 | 0.0914 | 0.355 |
| `tahoe_plate3:split` | 64 | 4.92 | 126.5 | 0.8818 | 0.8927 | 0.0924 | 0.355 |
| `tahoe_plate3:split` | 128 **(Default)** | 4.97 | 129.3 | 0.8845 | 0.8917 | 0.0931 | 0.354 |
| `tahoe_plate3:split` | 256 | 5.07 | 122.8 | 0.8881 | 0.8914 | 0.0933 | 0.354 |

## 2. Paired Wilcoxon Signed-Rank Significance & Win-Rates (Tahoe-100M, All 1,500+ Unseen Organ Groups)

| CellDrift vs. Comparator | Metric | Groups $n$ | CellDrift | Baseline | Win-Rate ↑ | Paired Wilcoxon $p$-value |
|---|---|---:|---:|---:|---:|---:|
| Naive Additive | `r2score_de` | 1541 | 0.8843 | 0.8191 | **97.1%** | `2.79e-248` |
| Naive Additive | `mse_de` | 1541 | 0.1003 | 0.1628 | **97.9%** | `7.69e-251` |
| Naive Additive | `pearson_delta_de` | 1541 | 0.7401 | 0.6600 | **86.0%** | `1.04e-180` |
| Naive Additive | `energy_de` | 1541 | 0.3630 | 0.5318 | **97.5%** | `1.52e-249` |
| CellFlow (scgpt) | `r2score_de` | 1541 | 0.8843 | 0.7644 | **93.7%** | `7.69e-220` |
| CellFlow (scgpt) | `mse_de` | 1541 | 0.1003 | 0.2235 | **94.0%** | `3.41e-225` |
| CellFlow (scgpt) | `pearson_delta_de` | 1541 | 0.7401 | 0.4257 | **91.2%** | `1.96e-224` |
| CellFlow (scgpt) | `energy_de` | 1541 | 0.3630 | 1.0573 | **98.9%** | `3.10e-251` |
| scDFM (pca) | `r2score_de` | 1541 | 0.8843 | 0.6890 | **96.2%** | `7.37e-241` |
| scDFM (pca) | `mse_de` | 1541 | 0.1003 | 0.3113 | **96.6%** | `3.42e-243` |
| scDFM (pca) | `pearson_delta_de` | 1541 | 0.7401 | 0.2907 | **93.1%** | `1.08e-233` |
| scDFM (pca) | `energy_de` | 1541 | 0.3630 | 1.2537 | **99.4%** | `3.65e-252` |
| ChemCPA | `r2score_de` | 1541 | 0.8843 | 0.6717 | **96.0%** | `1.88e-240` |
| ChemCPA | `mse_de` | 1541 | 0.1003 | 0.3322 | **96.3%** | `5.38e-243` |
| ChemCPA | `pearson_delta_de` | 1541 | 0.7401 | 0.2738 | **93.2%** | `5.31e-236` |
| ChemCPA | `energy_de` | 1541 | 0.3630 | 2.1367 | **99.9%** | `2.10e-253` |
| Squidiff (pca) | `r2score_de` | 1541 | 0.8843 | 0.6650 | **96.2%** | `1.58e-238` |
| Squidiff (pca) | `mse_de` | 1541 | 0.1003 | 0.3284 | **96.6%** | `7.73e-243` |
| Squidiff (pca) | `pearson_delta_de` | 1541 | 0.7401 | 0.3544 | **91.1%** | `1.14e-221` |
| Squidiff (pca) | `energy_de` | 1541 | 0.3630 | 1.8879 | **99.8%** | `2.15e-253` |
| CRISP (Strict) | `r2score_de` | 1541 | 0.8843 | 0.6289 | **95.4%** | `4.75e-232` |
| CRISP (Strict) | `mse_de` | 1541 | 0.1003 | 0.3604 | **95.8%** | `1.50e-236` |
| CRISP (Strict) | `pearson_delta_de` | 1541 | 0.7401 | 0.4418 | **85.3%** | `1.85e-196` |
| CRISP (Strict) | `energy_de` | 1541 | 0.3630 | 2.6740 | **99.7%** | `5.31e-253` |

## 3. Single-Cell Gene-Gene Co-Expression & Covariance Fidelity (Top-50 DEGs)

| Dataset:Split | Method | Groups | Cov Frobenius Err ↓ | Rel Cov Err ↓ | $\Delta\Sigma$ Off-Diag PCC ↑ | $\Delta\text{Var}$ PCC ↑ | Gene-Gene Corr PCC ↑ | Corr MAE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `neurips:split2` | CellDrift (Full) | 158 | 19.533 | 1.145 | +0.7596 | +0.5656 | +0.6481 | 0.0773 |
| `neurips:split2` | CellDrift (Anchor-Only / w/o Flow) | 158 | 20.455 | 1.138 | +0.7450 | +0.5719 | +0.6557 | 0.0720 |
| `neurips:split2` | Naive Additive | 158 | 27.514 | 1.642 | +0.7641 | +0.4519 | +0.6522 | 0.0761 |
| `neurips:split2` | No-Change Control | 158 | 36.603 | 2.049 | +0.0000 | +0.0000 | +0.6533 | 0.0747 |
| `neurips:split2` | CRISP (Strict) | 158 | 25.024 | 1.081 | +0.7964 | +0.6144 | +0.3877 | 0.3075 |
| `tahoe_plate3:split` | CellDrift (Full) | 358 | 5.147 | 0.696 | +0.4624 | +0.5254 | +0.1119 | 0.0918 |
| `tahoe_plate3:split` | CellDrift (Anchor-Only / w/o Flow) | 358 | 5.077 | 0.684 | +0.4983 | +0.5376 | +0.1548 | 0.0688 |
| `tahoe_plate3:split` | Naive Additive | 358 | 5.835 | 0.805 | +0.3804 | +0.3514 | +0.1368 | 0.0815 |
| `tahoe_plate3:split` | No-Change Control | 358 | 6.073 | 0.839 | +0.0000 | +0.0000 | +0.1365 | 0.0815 |

## 4. SciPlex3 4-Dose Pharmacological Response Curves (`10 nM -> 100 nM -> 1 uM -> 10 uM`)

| Unseen Line | Method | 4-Dose Drugs | Top-30 Curve PCC ↑ | Top-30 Curve Sp ↑ | Monotonicity (GT) | Global 748-pt PCC / Sp ↑ | 10uM Drug Rank Sp ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| A549 (`split`) | CellDrift | 187 | 0.093 | 0.153 | 0.57 (1.00) | 0.719 / 0.571 | 0.751 |
| A549 (`split`) | Naive Additive | 187 | 0.833 | 0.707 | 0.90 (1.00) | 0.879 / 0.719 | 0.816 |
| K562 (`split2`) | CellDrift | 187 | 0.220 | 0.253 | 0.63 (1.00) | 0.645 / 0.590 | 0.729 |
| K562 (`split2`) | Naive Additive | 187 | 0.959 | 0.907 | 1.00 (1.00) | 0.829 / 0.698 | 0.812 |
| K562 (`split2`) | CRISP (Strict, Raw) | 187 | 0.080 | 0.033 | 0.53 (1.00) | 0.299 / 0.246 | 0.353 |
| K562 (`split2`) | CRISP (Strict, Self-Ctrl Debiased) | 187 | 0.555 | 0.460 | 0.83 (1.00) | 0.434 / 0.405 | 0.541 |
| MCF7 (`split3`) | CellDrift | 187 | 0.070 | 0.127 | 0.53 (1.00) | 0.678 / 0.621 | 0.744 |
| MCF7 (`split3`) | Naive Additive | 187 | 0.972 | 0.887 | 1.00 (1.00) | 0.916 / 0.793 | 0.894 |

### 4B. Architectural Root-Cause Diagnosis & Zero-Parameter Post-LayerNorm Log-Molar Dose Fix

Inspection of default `CellDrift` above reveals a subtle architectural mechanism: although cross-drug potency ranking at 10 uM is already strong (`Sp = 0.729–0.751` vs CRISP `0.353`), within-drug 4-dose curves are nearly flat (`Top-30 Curve PCC = 0.070–0.220`) for two mathematical reasons:
1. **Scale-invariance of `LayerNorm`**: `encode_drug()` multiplies `h_d_raw` by a positive scalar `s = doser(h_d_raw, dose)`, immediately followed by `Linear -> LayerNorm` inside `shared_head` and `spec_head`. Because `LayerNorm(s · W h_d_raw + b)` normalizes out positive scalar factors `s`, only tiny bias-ratio residuals survive.
2. **Sub-decade compression**: `log1p(dose)` maps `[0.001, 0.01, 0.1]` nearly linearly instead of in log-molar decades.

Moving the identical scalar `doser` **after** `shared_head`/`spec_head` with log-molar encoding `log10(dose + 1e-4) + 4.0` (**0 extra parameters**, exact same `5.00M` budget, evaluated via `scripts/run_dose_encoding_diagnostic.py` across all 3 SciPlex3 strict zero-shot splits) completely resolves within-drug dose monotonicity while preserving or improving overall accuracy:

| Unseen Line | Variant | R²_de50 ↑ | MSE_de ↓ | Energy ↓ | Top-30 Curve PCC ↑ | Top-30 Curve Sp ↑ | Monotonicity ↑ | Global 748-pt PCC ↑ | 10uM Rank Sp ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A549 (`split`) | CellDrift (Default) | **0.5888** | 0.0171 | 0.146 | 0.093 | 0.153 | 0.57 | 0.719 | 0.751 |
| A549 (`split`) | **+PostNorm Log-Molar Dose (0 extra params)** | 0.5887 | **0.0163** | **0.144** | **0.924** | **0.953** | **1.00** | **0.832** | **0.756** |
| K562 (`split2`) | CellDrift (Default) | **0.2306** | **0.0086** | **0.154** | 0.220 | 0.253 | 0.63 | 0.645 | 0.729 |
| K562 (`split2`) | **+PostNorm Log-Molar Dose (0 extra params)** | 0.2290 | 0.0087 | 0.159 | **0.944** | **0.933** | **1.00** | **0.767** | **0.737** |
| MCF7 (`split3`) | CellDrift (Default) | **0.7461** | 0.0176 | 0.124 | 0.070 | 0.127 | 0.53 | 0.678 | 0.744 |
| MCF7 (`split3`) | **+PostNorm Log-Molar Dose (0 extra params)** | 0.7451 | **0.0164** | **0.119** | **0.904** | **0.927** | **1.00** | **0.786** | **0.763** |
| **3-Split Macro** | CellDrift (Default) | **0.5218** | 0.0144 | 0.141 | 0.128 | 0.178 | 0.58 | 0.681 | 0.741 |
| **3-Split Macro** | **+PostNorm Log-Molar Dose (0 extra params)** | 0.5209 | **0.0138** | **0.141** | **0.924** | **0.938** | **1.00 (90/90)** | **0.795** | **0.752** |

## 5. Compute, Latency & Parameter Efficiency Across Benchmarks

| Benchmark | Method | Params (M) | Train Time (s) ↓ | Eval/Pred (s) ↓ | Top-50 DEG $R^2$ ↑ | Energy ↓ |
|---|---|---:|---:|---:|---:|---:|
| Tahoe-100M (321K cells) | CellDrift | 4.97 | 61.6 | 15.0 | 0.8793 | 0.369 |
| Tahoe-100M (321K cells) | CellFlow (scgpt) | 8.20 | 48.0 | 54.4 | 0.7577 | 1.059 |
| Tahoe-100M (321K cells) | CRISP (Strict) | 9.45 | 2076.1 | 15.6 | 0.6164 | 2.706 |
| Tahoe-100M (321K cells) | ChemCPA | 9.02 | 145.7 | 15.7 | 0.6679 | 2.120 |
| Tahoe-100M (321K cells) | Squidiff (pca) | 52.08 | 378.2 | 53.3 | 0.6605 | 1.869 |
| Tahoe-100M (321K cells) | scDFM (pca) | 3.32 | 433.3 | 361.5 | 0.6845 | 1.244 |
| GBM Patient (155K cells) | CellDrift | 4.95 | 70.0 | 0.6 | 0.4486 | 0.590 |
| GBM Patient (155K cells) | CellFlow (scgpt) | 8.20 | 50.6 | 6.7 | 0.4488 | 0.586 |
| GBM Patient (155K cells) | CRISP (Strict) | 9.45 | 1897.6 | 0.2 | 0.2644 | 2.437 |
| GBM Patient (155K cells) | ChemCPA | 9.01 | 71.0 | 0.4 | 0.4876 | 1.353 |
| GBM Patient (155K cells) | Squidiff (pca) | 52.08 | 196.4 | 1.7 | 0.5066 | 1.474 |
| GBM Patient (155K cells) | scDFM (pca) | 3.31 | 420.4 | 9.1 | 0.5743 | 0.674 |
| NeurIPS PBMC (240K, 18K genes) | CellDrift | 15.16 | 93.3 | 73.4 | 0.5291 | 1.771 |
| NeurIPS PBMC (240K, 18K genes) | CellFlow (scgpt) | 8.20 | 56.0 | 125.2 | 0.5043 | 2.322 |
| NeurIPS PBMC (240K, 18K genes) | CRISP (Strict) | 9.45 | 2190.2 | 156.1 | 0.4941 | 3.102 |
| NeurIPS PBMC (240K, 18K genes) | ChemCPA | 29.35 | 393.5 | 99.8 | 0.4604 | 3.374 |
| NeurIPS PBMC (240K, 18K genes) | Squidiff (pca) | 52.08 | 259.8 | 206.4 | 0.4450 | 3.545 |
| NeurIPS PBMC (240K, 18K genes) | scDFM (pca) | 3.33 | 535.5 | 1067.6 | 0.4429 | 2.640 |
| NeurIPS PBMC (240K, 18K genes) | CellOT | — | 253.1 | 135.8 | 0.5157 | 2.244 |

