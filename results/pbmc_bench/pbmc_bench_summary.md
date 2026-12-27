# PBMC-Bench Cross-Platform Zero-Shot Transfer Benchmark (9 Sequencing Technologies)

- **Zero retraining**: Saved NeurIPS-trained models applied directly to external `pbmc_bench_pp_all.h5ad` (31,021 cells across 9 sequencing technologies: `10x Chromium (v3)`, `10x Chromium (v2)`, `v2 A/B`, `Drop-seq`, `inDrops`, `Seq-Well`, `CEL-Seq2`, `Smart-seq2`).
- **Aligned overlapping gene panel**: `13346` genes (`X_scGPT_blood`, cosine similarity `0.9632` to NeurIPS `X_scGPT`).
- **Fair dual CRISP evaluation**: Includes both the exact CRISP tutorial formula (`yp_drug - ctrl_bench`) and a self-control debiased variant (`yp_drug - yp_dmso`) that cancels cross-platform baseline offsets.

## 1. Strict Unseen-Cell-Type + Cross-Platform (`neurips:split2`: B cell & CD4+ T cell × 9 Platforms)

| Method | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 Sign ↑ | Up25 PrΔ ↑ | Up25 MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRISP (Official, Official Eval) | 0.4412 | +0.2222 | +0.0854 | 4.9333 | 0.9684 | +0.0838 | 2.1696 |
| CRISP (Official, Self-Ctrl Debiased) | 0.6065 | +0.2801 | +0.2291 | 0.6827 | 0.6691 | +0.0659 | 0.7127 |
| CRISP (Strict, Official Eval) | 0.4657 | +0.2452 | +0.1200 | 5.2332 | 0.9644 | +0.0823 | 2.8519 |
| CRISP (Strict, Self-Ctrl Debiased) | 0.6876 | +0.5422 | +0.4877 | 0.6358 | 0.8307 | +0.1443 | 0.4915 |
| CellDrift (Strict) | 0.7770 | +0.5909 | +0.5899 | 0.6919 | 0.6864 | +0.2359 | 0.6431 |
| Naive Additive | 0.8546 | +0.7013 | +0.7061 | 0.5711 | 0.8254 | +0.3802 | 0.3181 |

## 2. Strict Distant-Lineage + Cross-Platform (`neurips:split`: CD14+/CD16+ Monocytes -> Myeloid × 9 Platforms)

| Method | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 Sign ↑ | Up25 PrΔ ↑ | Up25 MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRISP (Official, Official Eval) | 0.4579 | +0.0589 | -0.0133 | 3.5099 | 0.9040 | +0.1567 | 2.1300 |
| CRISP (Official, Self-Ctrl Debiased) | 0.5161 | +0.2820 | +0.2802 | 1.2964 | 0.4407 | +0.0107 | 3.3580 |
| CellDrift (Strict) | 0.5349 | +0.3903 | +0.3212 | 1.1259 | 0.5323 | +0.2093 | 2.5086 |
| Naive Additive | 0.5743 | +0.4667 | +0.3650 | 1.0963 | 0.5943 | +0.1298 | 2.4396 |

## 3. Strict Unseen-Cell-Type + Cross-Platform (`neurips:split3`: NK & Cytotoxic T × 9 Platforms)

| Method | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 Sign ↑ | Up25 PrΔ ↑ | Up25 MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CellDrift (Strict) | 0.6020 | +0.4095 | +0.3073 | 0.3840 | 0.5902 | +0.1908 | 0.9155 |
| Naive Additive | 0.6339 | +0.4193 | +0.3303 | 0.3584 | 0.6826 | +0.2245 | 0.7371 |

## 4. Exact CRISP Tutorial Protocol (`neurips:split` model -> Seen PBMC Lineages × 9 Platforms)

| Method | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 Sign ↑ | Up25 PrΔ ↑ | Up25 MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRISP (Official, Official Eval) | 0.4129 | +0.0521 | -0.0404 | 3.1745 | 0.9784 | +0.1713 | 3.0036 |
| CRISP (Official, Self-Ctrl Debiased) | 0.6891 | +0.4499 | +0.3105 | 0.4279 | 0.7560 | +0.1422 | 0.9103 |
| CellDrift (Strict) | 0.9038 | +0.5840 | +0.5122 | 0.3976 | 0.7363 | +0.3038 | 0.6596 |
| Naive Additive | 0.8788 | +0.6347 | +0.5667 | 0.3429 | 0.9684 | +0.4956 | 0.2578 |

## 5. Per-Platform Breakdown (`unseen_split2`: B cell & CD4+ T cell)

| Platform | CellDrift SignAcc / PrΔ / Sp | CRISP Strict (Raw) SignAcc / PrΔ | CRISP Strict (Debiased) SignAcc / PrΔ | CRISP Official (Debiased) SignAcc / PrΔ | Naive Add SignAcc / PrΔ | CellDrift `d_cos` / `α(e0)` |
|---|---:|---:|---:|---:|---:|---:|
| 10x Chromium (v2) | **0.785 / +0.577 / +0.592** | 0.531 / +0.285 | 0.713 / +0.592 | 0.592 / +0.263 | 0.865 / +0.684 | 0.0384 / 0.413 |
| 10x Chromium (v2) A | **0.768 / +0.589 / +0.594** | 0.464 / +0.259 | 0.656 / +0.503 | 0.537 / +0.157 | 0.847 / +0.700 | 0.0528 / 0.306 |
| 10x Chromium (v2) B | **0.775 / +0.581 / +0.593** | 0.452 / +0.252 | 0.622 / +0.472 | 0.557 / +0.191 | 0.853 / +0.689 | 0.0472 / 0.346 |
| 10x Chromium (v3) | **0.787 / +0.603 / +0.603** | 0.489 / +0.298 | 0.677 / +0.572 | 0.591 / +0.277 | 0.866 / +0.711 | 0.0441 / 0.363 |
| CEL-Seq2 | **0.779 / +0.604 / +0.588** | 0.416 / +0.205 | 0.799 / +0.643 | 0.796 / +0.622 | 0.857 / +0.715 | 0.0862 / 0.118 |
| Drop-seq | **0.791 / +0.604 / +0.597** | 0.535 / +0.265 | 0.693 / +0.577 | 0.571 / +0.181 | 0.871 / +0.713 | 0.0635 / 0.222 |
| Seq-Well | **0.764 / +0.594 / +0.581** | 0.441 / +0.238 | 0.653 / +0.517 | 0.528 / +0.137 | 0.837 / +0.706 | 0.0839 / 0.147 |
| Smart-seq2 | **0.777 / +0.609 / +0.587** | 0.430 / +0.169 | 0.765 / +0.545 | 0.801 / +0.598 | 0.854 / +0.721 | 0.1066 / 0.072 |
| inDrops | **0.766 / +0.559 / +0.573** | 0.435 / +0.236 | 0.610 / +0.458 | 0.485 / +0.095 | 0.841 / +0.672 | 0.0922 / 0.124 |

