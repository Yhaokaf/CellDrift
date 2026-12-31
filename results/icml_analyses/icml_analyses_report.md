# Unified Strict Native Specialized Analyses (Co-Expression, 4-Dose, 3-Seed Stability & Efficiency)

## 1. NeurIPS `split2` Single-Cell Gene-Gene Co-Expression Fidelity (158 OOD Groups)

| Method | CovFrob ↓ | RelFrob ↓ | ΔCov PCC ↑ | ΔVar PCC ↑ | Gene Corr PCC ↑ | Gene Corr MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| celldrift | 19.659 | 1.088 | +0.7553 | +0.5764 | +0.6356 | 0.0740 |
| crisp | 24.698 | 1.015 | +0.8035 | +0.6147 | +0.4068 | 0.3066 |
| chemcpa | 30.824 | 0.986 | +0.7861 | +0.5789 | +0.4933 | 0.3037 |
| cellflow | 82.287 | 3.340 | -0.4744 | +0.0692 | +0.5066 | 0.3139 |
| naive_additive | 27.520 | 1.643 | +0.7636 | +0.4515 | +0.6523 | 0.0761 |

## 2. SciPlex3 K562 4-Dose Pharmacological Response Curves (`10 nM → 100 nM → 1 μM → 10 μM`)

| Method | Top-30 Curve PCC ↑ | Top-30 Curve Sp ↑ | Monotonicity ↑ | Global 748-pt PCC ↑ | Global Sp ↑ | 10 μM Rank Sp ↑ |
|---|---:|---:|---:|---:|---:|---:|
| celldrift | 0.863 | 0.940 | 0.97 | 0.667 | 0.640 | 0.731 |
| crisp | 0.671 | 0.627 | 0.87 | 0.313 | 0.146 | 0.402 |
| chemcpa | -0.068 | 0.030 | 0.50 | 0.605 | 0.021 | 0.100 |
| cellflow | 0.933 | 0.920 | 1.00 | 0.663 | 0.631 | 0.729 |
| naive_additive | 0.957 | 0.893 | 1.00 | 0.819 | 0.679 | 0.803 |

## 3. CellDrift v2 3-Seed Stability (`seeds = 1327, 42, 2025`, 63 Runs Across All 21 Splits)

| Benchmark | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Tahoe-100M `clean3` (5-Fold) | 0.9026 ± 0.0006 | 0.6873 ± 0.0013 | 0.7931 ± 0.0014 | 0.0582 ± 0.0003 | 0.6688 ± 0.0025 | 0.3389 ± 0.0017 |
| neurips | 0.9515 ± 0.0003 | 0.5267 ± 0.0016 | 0.5813 ± 0.0013 | 0.4599 ± 0.0077 | 0.5373 ± 0.0030 | 1.7687 ± 0.0143 |
| sciplex3_std | 0.9686 ± 0.0004 | 0.5236 ± 0.0004 | 0.6686 ± 0.0008 | 0.0143 ± 0.0000 | 0.2927 ± 0.0033 | 0.1412 ± 0.0003 |
| sciplex3_dual | 0.8689 ± 0.0009 | 0.4492 ± 0.0008 | 0.5549 ± 0.0003 | 0.0934 ± 0.0001 | 0.2541 ± 0.0111 | 0.6550 ± 0.0013 |
| gbm_matched | 0.8294 ± 0.0048 | 0.6014 ± 0.0140 | 0.6775 ± 0.0117 | 0.1056 ± 0.0037 | 0.4114 ± 0.0293 | 0.4753 ± 0.0096 |
| gbm_all4 | 0.8110 ± 0.0030 | 0.4767 ± 0.0055 | 0.6334 ± 0.0031 | 0.1654 ± 0.0025 | 0.1212 ± 0.0071 | 0.5498 ± 0.0125 |

## 4. Compute & Parameter Efficiency Across All Applicable Splits (`seed=1327`)

| Method | Splits | Median Params (M) | Median Train (s) | Total Train (h) | Median Infer (s) |
|---|---:|---:|---:|---:|---:|
| **CellDrift v2 (Full)** | 21 | 6.68 | 111 | 0.94 | 15.2 |
| CellFlow (inverse PCA) | 21 | 71.81 | 2202 | 15.01 | 8.6 |
| CRISP (per-cell FM) | 21 | 9.14 | 3728 | 23.09 | 13.4 |
| chemCPA (Lightning mean) | 21 | 4.43 | 7063 | 39.41 | 9.4 |
| PRnet (SciPlex Gaussian) | 21 | 2.10 | 1077 | 11.28 | 13.2 |
| Squidiff (PCA DDIM-50) | 21 | 53.78 | 383 | 2.38 | 214.2 |
| CellOT (AE-50 ICNN) | 16 | 19.71 | 7113 | 33.16 | 11.1 |
| scGen (official VAE) | 16 | 9.53 | 2606 | 13.85 | 13.6 |
