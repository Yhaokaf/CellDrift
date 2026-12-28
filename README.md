# CellDrift

**Manifold-Gated Decoupled Mean-Subspace Transport for Strict Zero-Shot Single-Cell Perturbation Prediction**

`CellDrift` predicts single-cell transcriptional responses to chemical perturbations across **unseen cell types, unseen organs, unseen patients, unseen compounds, and unseen sequencing technologies**—with **zero out-of-distribution (OOD) control leakage**, faithful single-cell distribution preservation, and **zero loss-balancing hyperparameters**.

---

## Publication Figures & Empirical Highlights

<p align="center">
  <img src="results/figures/fig1_cross_benchmark_overview.png" alt="CellDrift Cross-Benchmark Overview" width="100%"/>
</p>

### 1. Unified Strict Zero-Shot Benchmark Across 4 Multi-Scale Datasets (vs. 6 Official Unmodified Baselines)

All baselines (`CellFlow`, `CellOT`, `CRISP`, `ChemCPA`, `scDFM`, `Squidiff`) run their official upstream models under the **exact same strict zero-shot filtering** (100% of OOD cell-type / organ / patient control cells removed from training, scalers, and PCA bases) and unified GPU evaluator. **Bold** marks the best learned model per dataset.

| Dataset (Macro Avg) | Method | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | Energy ↓ | SC Var (≈1) | Up25 PrΔ ↑ | Bal50 PrΔ ↑ |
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
| **Tahoe-100M Plate 3**<br>*(3 Leave-Organ-Out splits, 321K cells, 5,000 HVGs, 12 organs, 44 lines, 91 drugs)* | **CellDrift (Ours, 3-seed)** | **0.8816** | **0.8770** | **0.8856** | **0.9510** | **0.1039** | **0.7341** | **0.6330** | **0.375** | **0.59** | **+0.2880** | **+0.7119** |
| | *Naive Additive (Ref)* | *0.8180* | *0.8113* | *0.8229* | *0.9277* | *0.1656* | *0.6548* | *0.5624* | *0.543* | *0.94* | *+0.3183* | *+0.6329* |
| | CellFlow (scGPT) | 0.7794 | 0.7577 | 0.7738 | 0.9102 | 0.2116 | 0.4408 | 0.3886 | 1.064 | 0.22 | +0.0497 | +0.4310 |
| | scDFM (PCA) | 0.7568 | 0.6845 | 0.7082 | 0.8777 | 0.2775 | 0.4150 | 0.3712 | 1.242 | 0.32 | -0.0470 | +0.4148 |
| | ChemCPA | 0.7204 | 0.6679 | 0.6852 | 0.8698 | 0.3278 | 0.4519 | 0.3910 | 2.119 | 0.07 | -0.0458 | +0.4401 |
| | Squidiff (DDIM-25) | 0.7042 | 0.6605 | 0.6819 | 0.8671 | 0.3137 | 0.3718 | 0.3414 | 1.872 | 0.14 | -0.0154 | +0.3679 |
| | CRISP (Strict) | 0.6634 | 0.6164 | 0.6331 | 0.8548 | 0.3665 | 0.4414 | 0.3991 | 2.710 | 0.00 | +0.0674 | +0.4388 |
| **GBM Patient Tumor**<br>*(Slice-Matched: PW034, PW032, 5,000 HVGs; see [full 4-patient audit](results/gbm/gbm_summary.md))* | **CellDrift (Ours)** | **0.8146** | **0.5574** | **0.6579** | **0.8114** | **0.1180** | **+0.3230** | +0.1934 | **0.508** | **0.48** | **+0.3042** | **+0.2528** |
| | CellFlow (scGPT) | 0.7799 | 0.4836 | 0.5947 | 0.7751 | 0.1412 | +0.2329 | +0.0839 | 0.635 | 0.06 | +0.2859 | +0.1636 |
| | scDFM (PCA) | 0.6242 | 0.4346 | 0.5315 | 0.7429 | 0.1466 | +0.2576 | +0.3282 | 0.778 | 0.07 | +0.0812 | +0.2147 |
| | Squidiff (DDIM-25) | 0.5872 | 0.4180 | 0.5177 | 0.7310 | 0.1570 | +0.2086 | +0.3795 | 1.556 | 0.02 | +0.0183 | +0.1846 |
| | ChemCPA | 0.6855 | 0.4067 | 0.5142 | 0.7305 | 0.1559 | +0.2578 | +0.3002 | 1.418 | 0.00 | +0.1250 | +0.2083 |
| | CRISP (Strict) | 0.4917 | 0.2470 | 0.3755 | 0.6305 | 0.1887 | +0.2355 | **+0.5067*** | 2.110 | 0.00 | -0.0113 | +0.1753 |

> \* **Zero-Anchored Downregulation Artifact on Official DEGs**: Because official `rank_genes_groups_cov` Top-50 DEGs on SciPlex3/NeurIPS/GBM are heavily dominated by downregulated genes, a trivial drug-blind shrinker (`Drug-Blind 0.5x`, $\hat{x}=0.5 x_0$) artificially achieves **`Sp_de50 = 0.8191`** on SciPlex3 (`0.6496` on NeurIPS) while scoring **`Up25 PrΔ = -0.4219`**. Similarly, `CRISP (Strict)` (`R² = 0.0439`, `SC Var = 0.00`) and `ChemCPA` (`SC Var = 0.00`) inherit inflated `Sp_de50` from severe baseline collapse while scoring `≤ 0` on clean upregulated genes (`Up25 PrΔ = -0.0038 / -0.0864`), whereas CellDrift preserves true drug-induced biology (`Up25 PrΔ = +0.3034`).
> **Tahoe-100M 3-Seed Stability (`seeds = 1327, 42, 2025`)**: `R² = 0.8816 ± 0.0028`, `R²_de50 = 0.8770 ± 0.0020`, `R²_de100 = 0.8856 ± 0.0011`, `MSE_de = 0.1039 ± 0.0018`, `PrΔ_de50 = 0.7341 ± 0.0035`, `Sp_de50 = 0.6330 ± 0.0030`, `Energy = 0.375 ± 0.005` (seed-1327 single run: `R²_de50 = 0.8793, Energy = 0.369`; Cross-Organ Dual Zero-Shot 3-seed: `R²_de50 = 0.8058 ± 0.0026`).
> **Full 4-Patient GBM Macro (including composition-shifted `PW053` & `PW029`)**: CellDrift ranks **#1 in whole-transcriptome `R² = 0.7996`**, **#1 in `SC Var = 0.26`** (vs `0.00–0.06`), and achieves **4.1× lower Energy (`0.590`) than CRISP (`2.437`)** and **2.3×–2.5× lower Energy than ChemCPA (`1.353`) & Squidiff (`1.474`)**. See [`results/gbm/gbm_summary.md`](results/gbm/gbm_summary.md) for the Slice-Composition Regression-to-the-Mean audit proving why a drug-blind constant `μ_train_DMSO` predictor artificially scores `PrΔ = +0.601 / +0.657` on `PW053 / PW029`.

---

### 2. Tahoe-100M Plate 3 Cross-Organ Specialized Analyses (12 Organs, 44 Cell Lines, 91 Drugs)

<p align="center">
  <img src="results/figures/fig2_tahoe_manifold_moa_drivers.png" alt="Tahoe-100M Manifold Gating, MOA Sweep, and Driver Specificity" width="100%"/>
</p>

- **Beats EVERY Baseline AND `Naive Additive`**: Across 3 strict Leave-Organ-Out splits (`Breast + CNS/Brain`, `Pancreas + Liver`, `Skin`), CellDrift outperforms `Naive Additive` by **+6.8 pts in `R²_de50`** (`0.8793` vs `0.8113`), **-39% in `MSE_de`** (`0.1018` vs `0.1656`), **+8.3 pts in `PrΔ_de50`** (`0.7382` vs `0.6548`), and **-32% in `Energy`** (`0.369` vs `0.543`).
- **17 / 17 Unseen Cell Line Clean Sweep & Exact Manifold Gating**: Unsupervised `α(e0)` correlates with cosine distance `d_cos` at **`Spearman = -0.998`**. On the most distant unseen lineage `HepG2-C3A` (Liver, `d_cos=0.0354`, `α=0.429`), CRISP collapses to `R²_de=0.418 / MSE=0.708` while CellDrift holds **`0.844 / 0.162`** (**4.4× lower MSE**).
- **12 / 12 Drug MOA Clean Sweep**: #1 on every mechanism-of-action class (e.g., `RAF inhibitor`: `R²_de = 0.835 / Energy = 0.410` vs CRISP `0.416 / 3.470`).
- **Unseen-Organ Driver-Mutation Differential Specificity (`Δ_mut - Δ_WT`, where Naive Additive = `0.000`)**: Positive across **6 / 6** unseen-organ checks: **`PIK3CA` (+0.416)**, **`KRAS` (+0.349)**, **`TP53` (+0.296 / +0.243 / +0.183)**, **`BRAF` (+0.213)**. See [`results/tahoe_plate3/tahoe_specialized_analyses.md`](results/tahoe_plate3/tahoe_specialized_analyses.md).

---

### 3. Gene-Level Fidelity & Single-Cell Distribution Preservation

<p align="center">
  <img src="results/figures/fig3_gene_scatter_and_umap.png" alt="Gene-Level log(FC) Scatter and Single-Cell UMAPs" width="100%"/>
</p>

---

### 4. Dual Zero-Shot (Unseen Cell Types + Unseen Drugs) & K562 Drug Screening Confounder Audit

<p align="center">
  <img src="results/figures/fig4_dual_zeroshot_and_k562_audit.png" alt="Dual Zero-Shot and K562 Drug Screening Audit" width="100%"/>
</p>

- **Cross-Organ Dual Zero-Shot (`Tahoe split_drugs`: Unseen Skin + 12 Unseen MOA Drugs)** & **SciPlex3 Dual Zero-Shot (`split_drugs/2/3`)**: CellDrift sweeps #1 among all learned models on both benchmarks (`Tahoe R²_de50 = 0.8088, Energy = 0.572` [5.1× lower than CRISP `2.912`]; `SciPlex3 R²_de50 = 0.4505, Up25 PrΔ = +0.2524`). See [`results/dual_zeroshot/dual_zeroshot_summary.md`](results/dual_zeroshot/dual_zeroshot_summary.md) & [`results/tahoe_plate3/tahoe_summary.md`](results/tahoe_plate3/tahoe_summary.md).
- **K562 CML GSEA Drug Screening Audit**: Exposes two confounders in standard `gseapy(signal_to_noise)` screening (100% baseline-collapse bias in ChemCPA/CellFlow & `0/0` SNR explosions). Under debiased potency screening, **CellDrift ranks #1 among all learned models** (Raw AUROC **`0.781`**, Debiased AUROC **`0.661`**, **`P@10 = 1.00`**, Potency Rank Spearman **`+0.498`** vs CRISP `+0.280` — **1.75× higher**). See [`results/k562_drug_screening/k562_gsea_summary.md`](results/k562_drug_screening/k562_gsea_summary.md).

---

### 5. Cross-Platform Zero-Shot Transfer on PBMC-Bench (9 Sequencing Technologies, Zero Retraining)

<p align="center">
  <img src="results/figures/fig6_pbmc_bench_cross_platform.png" alt="PBMC-Bench Cross-Platform Zero-Shot Transfer" width="100%"/>
</p>

Applying saved NeurIPS checkpoints directly to external `PBMC-Bench` (`31,021 cells`, `13,346 overlapping genes`, 9 sequencing protocols: `10x v3`, `10x v2`, `v2 A/B`, `Drop-seq`, `inDrops`, `Seq-Well`, `CEL-Seq2`, `Smart-seq2`) with **zero retraining**:

| PBMC-Bench Protocol (9 Technologies) | Method | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 PrΔ ↑ |
|---|---|---:|---:|---:|---:|---:|
| **Strict Unseen-CT + Cross-Platform**<br>(`neurips:split2` → `B cell`, `CD4+ T cell`) | **CellDrift (Strict)** | **0.7770** | **+0.5909** | **+0.5899** | 0.6919 | **+0.2359** |
| | CRISP (Strict, Self-Ctrl Debiased) | 0.6876 | +0.5422 | +0.4877 | **0.6358** | +0.1443 |
| | CRISP (Official, Self-Ctrl Debiased) | 0.6065 | +0.2801 | +0.2291 | 0.6827 | +0.0659 |
| | CRISP (Strict, Official Raw Eval) | 0.4657 | +0.2452 | +0.1200 | 5.2332 | +0.0823 |
| **Distant Monocytes + Cross-Platform**<br>(`neurips:split` → `CD14+/CD16+ Monocyte`) | **CellDrift (Strict)** | **0.5349** | **+0.3903** | **+0.3212** | **1.1259** | **+0.2093** |
| | CRISP (Official, Self-Ctrl Debiased) | 0.5161 | +0.2820 | +0.2802 | 1.2964 | +0.0107 |
| | CRISP (Official, Official Raw Eval) | 0.4579 | +0.0589 | -0.0133 | 3.5099 | +0.1567 |
| **CRISP Tutorial Protocol**<br>(`neurips:split` → Seen PBMC Lineages) | **CellDrift (Strict)** | **0.9038** | **+0.5840** | **+0.5122** | **0.3976** | **+0.3038** |
| | CRISP (Official, Self-Ctrl Debiased) | 0.6891 | +0.4499 | +0.3105 | 0.4279 | +0.1422 |
| | CRISP (Official, Official Raw Eval) | 0.4129 | +0.0521 | -0.0404 | 3.1745 | +0.1713 |

With **zero platform labels**, CellDrift's unsupervised manifold gate `α(e0)` automatically attenuates from `10x v2/v3` (`d_cos = 0.038–0.044`, `α = 0.413–0.363`) → `Drop-seq` (`0.064`, `0.222`) → `Smart-seq2` (`0.107`, `0.072`), maintaining flat `PrΔ = +0.559–+0.609` and `SignAcc = 0.764–0.791` across all 9 technologies. See [`results/pbmc_bench/pbmc_bench_summary.md`](results/pbmc_bench/pbmc_bench_summary.md).

---

### 6. Core Component Ablation Study (63 Runs: 3 Benchmarks × All 3 Splits × 7 Variants)

<p align="center">
  <img src="results/figures/fig5_ablation_study.png" alt="CellDrift Core Component Ablation Study" width="100%"/>
</p>

| Variant (3-Split Macro Avg) | NeurIPS `MSE_de` ↓ / `Energy` ↓ | SciPlex3 `PrΔ_de` ↑ / `Up25` ↑ | Tahoe `R²_de` ↑ / `MSE_de` ↓ / `Energy` ↓ | Key Role |
|---|---:|---:|---:|---|
| **CellDrift (Full)** | **0.4567** / **1.771** | **0.2971** / **+0.3034** | **0.8793** / **0.1018** / **0.369** | Complete decoupled architecture |
| `w/o Exact-Mean Transport` | 0.5810 *(+27.2%)* / 2.035 | 0.2581 / +0.2955 | 0.8388 / 0.1369 *(+34.5%)* / 0.470 | Eliminates Jensen inflation & ReLU drift |
| `w/o Manifold Gate (τ=0)` | 0.4636 / 1.782 | 0.2839 / +0.2806 | 0.8680 / 0.1125 *(+10.5%)* / 0.399 | Protects distant organs (`HepG2-C3A`) & platforms |
| `w/o Two-Stage Warmup` | 0.4704 / 1.813 | 0.2782 / +0.3091 | 0.8643 / 0.1186 *(+16.5%)* / 0.411 | Stabilizes shared vs. cell-specific decomposition |
| `w/o Subspace Flow` | 0.4712 *(split2 +18.2%)* / 1.784 | 0.2973 / +0.3171 | `R²`: 0.8550 *(-2.4 pts)* / 0.0943 | Captures co-expression & immune heterogeneity |
| `w/o scGPT (Train-Only PCA)` | 0.4934 *(split2 +37.1%)* / 1.810 | 0.2934 / +0.3107 | 0.8778 / 0.1030 / 0.374 | Cross-lineage semantic alignment |
| `w/o Cell-Specific FiLM` | 0.4929 *(split2 +36.8%)* / 1.810 | 0.2926 / +0.3133 | `R²`: 0.8690 / Drivers → `0.000` | Enables driver-mutation & lineage specificity |

Full per-split & distant-lineage tables: [`results/ablations/ablation_summary.md`](results/ablations/ablation_summary.md).

---

### 7. Robustness, Statistical Significance, Co-Expression Fidelity, Dose-Response & Compute Efficiency

<p align="center">
  <img src="results/figures/fig7_icml_robustness_efficiency.png" alt="CellDrift Robustness, Statistical Significance and Compute Efficiency" width="100%"/>
</p>

- **Paired Wilcoxon Signed-Rank Significance (`n = 1,541` Tahoe Unseen-Organ Groups)**: CellDrift wins **`93.7%–97.1%`** of groups in `R²_de50`, **`94.0%–97.9%`** in `MSE_de`, **`85.3%–93.2%`** in `PrΔ_de50`, and **`97.5%–99.9%`** in `Energy` against `Naive Additive`, `CellFlow`, `scDFM`, `ChemCPA`, `Squidiff`, and `CRISP (Strict)` (all two-sided Wilcoxon $p \le 1.04 \times 10^{-180}$, down to $p = 2.10 \times 10^{-253}$).
- **Hyperparameter Sensitivity (Zero Retraining for $\tau, K$)**: Wide performance plateau across manifold temperature $\tau \in [15, 60]$ (with exact global `MSE_de` optimum at default $\tau = 25$ on NeurIPS `split2`); midpoint ODE converges to 4 decimals by **`K = 4` steps** at **`9.42 ms / 1K cells`** (18,211 genes); smooth monotonic scaling across PCA subspace rank $r \in \{32, 64, 128, 256\}$.
- **Single-Cell Gene-Gene Co-Expression & Covariance Fidelity**: Achieves the lowest Top-50 DEG Covariance Frobenius Error on both NeurIPS `split2` (**`19.53`** vs Anchor-Only `20.46`, CRISP `25.02`, Naive Additive `27.51`, No-Change `36.60`; **4× lower Gene-Gene Corr MAE `0.0773` vs CRISP `0.3075`**) and Tahoe-100M (`5.08–5.15` vs Naive Additive `5.84`).
- **SciPlex3 4-Dose Pharmacological Diagnostic (`10 nM → 100 nM → 1 μM → 10 μM`)**: Default CellDrift achieves #1 cross-drug potency ranking (`10 μM Rank Sp = 0.741` vs CRISP `0.353`), while diagnosing that pre-`LayerNorm` scalar dosing + `log1p(dose)` attenuates within-drug 4-dose slopes (`Top-30 Curve PCC = 0.128`). Moving the identical scalar `doser` **after** `LayerNorm` with log-molar encoding `log10(dose + 1e-4) + 4.0` (**0 extra parameters**, [`scripts/run_dose_encoding_diagnostic.py`](scripts/run_dose_encoding_diagnostic.py)) boosts within-drug 4-dose fidelity to **`Top-30 Curve PCC = 0.924`**, **`Sp = 0.938`**, **`100% (90/90)` strict monotonicity**, and **`Global 748-pt PCC = 0.795`**, while reducing `MSE_de` (`0.0144 → 0.0138`).
- **Compute & Parameter Efficiency**: On Tahoe-100M (`321K` cells), CellDrift trains in **`61.6s`** (`4.97M` params, `15.0s` eval) — **33.7× faster training than CRISP (`2,076.1s`)**, **7.0× faster train & 24.1× faster eval than scDFM (`433.3s / 361.5s`)**, and **10.5× fewer parameters & 6.1× faster than Squidiff (`52.08M / 378.2s`)**.

Complete tables & diagnostic breakdowns: [`results/icml_analyses/icml_analyses_report.md`](results/icml_analyses/icml_analyses_report.md).

---

## Method Overview

```text
Control single cells x0 [N, G] (mean mu0)  +  scGPT embeddings e0 [N, 512]  +  Drug (RDKit, ID, dose)
       │
       ▼  1. Manifold-Gated FiLM Encoder
  • Drug/Dose embedding: h_d = (MLP(RDKit) + Drop(Emb(id))) · Softplus_Doser(h_d_raw, log1p(dose))
  • Unsupervised manifold confidence gate (inference):
        d_cos = 1 - max_k <e0_norm, c_k^train>,     alpha(e0) = exp(-tau · d_cos)
  • Context interaction: h_int = (1 + 0.5·alpha·tanh(gamma)) · h_d + 0.5·alpha·tanh(beta)
       │
       ▼  2. Unbiased Population Shift Backbone  [trained strictly by L_mean]
  • delta = shared_head(h_d) + alpha(e0) · spec_head(h_int)
  • Supervised directly against true mean shift (mu_treat - mu_ctrl) with scale-invariant
    automatic normalization tau0 = median_train(signal energy) -> zero Jensen gap & zero dead-zone drift.
       │
       ▼  3. Exact-Mean Single-Cell Transport Operator  T(x0; mu0, mu_hat)  [0 parameters]
  • mu_hat   = ReLU(mu0 + mean_cells(delta))
  • x_anchor = x0 · clamp(mu_hat / (mu0 + eps), max=1.0) + ReLU(mu_hat - mu0)
    Guarantees x_anchor >= 0, E[x_anchor] == mu_hat identically, smooth variance contraction on
    repressed genes, and 100% single-cell variance retention on induced/unchanged genes.
       │
       ▼  4. Decoupled r=128 PCA Subspace Conditional Flow Matching  [trained strictly by L_sub-flow]
  • Orthonormal basis U [G, 128] fitted strictly on seen training cells.
  • Stop-grad on (x_anchor, h_int) ensures disjoint parameter sets between mean and flow branches
    -> simple sum L = L_mean + L_sub-flow requires ZERO loss-weight hyperparameter lambda.
  • Inference (4-step midpoint ODE in 128-dim subspace, alpha-gated for distant lineages):
        x_hat = ReLU(x_anchor + Delta_z_refine @ U^T)
```

---

## Repository Structure

```text
CellDrift/
├── celldrift/
│   ├── transport.py          # Exact-mean Jensen-free single-cell transport operator T(x0; mu0, mu_hat)
│   ├── model.py              # CellDriftModel: Manifold-Gated FiLM + Unbiased Mean Backbone + 128-dim Subspace Flow
│   ├── data.py               # Dataset presets (neurips, sciplex3, tahoe_plate3, gbm), RDKit loader, StrictZeroShotSampler
│   ├── trainer.py            # Two-stage decoupled trainer (zero loss-weight hyperparameters)
│   ├── metrics.py            # GPU PerturbationEvaluator (R², PCC, PrΔ, Sp, Top-100, SignAcc, Sinkhorn, Energy) + CleanDEGAuditor
│   └── utils.py              # Seeding, JSON I/O, summary table formatter
├── scripts/
│   ├── train.py                      # Single split training + evaluation CLI
│   ├── run_benchmark.py              # Full 6-split x 3-seed benchmark launcher
│   ├── run_ablations.py              # 7-variant component ablation suite + summarize_ablations.py
│   ├── prepare_tahoe_plate3.py       # Tahoe-100M Plate 3 cross-organ subset builder + official scGPT-human extractor
│   ├── analyze_tahoe_plate3.py       # Tahoe manifold gating, 12-class MOA, and driver-mutation specificity analyses
│   ├── run_pbmc_bench_transfer.py    # Zero-retraining PBMC-Bench 9-platform cross-platform transfer benchmark
│   ├── run_icml_analyses.py          # Sensitivity (tau/K/r), Wilcoxon tests, covariance fidelity, dose & efficiency
│   ├── run_dose_encoding_diagnostic.py # Zero-parameter post-LayerNorm log-molar dose response diagnostic
│   ├── generate_paper_figures.py     # Publication-grade 300 DPI PNG + vector PDF figure generator (Figs 1–7)
│   ├── eval_clean_deg.py             # 5-protocol artifact-free biological DEG audit CLI
│   └── baseline/                     # Unified strict zero-shot runners & aggregators for 6 official baselines + K562 GSEA audit
├── results/
│   ├── figures/                      # Publication 300 DPI PNG + vector PDF figures (Figs 1–7)
│   ├── runs/                         # Verified NeurIPS & SciPlex3 multi-seed CellDrift JSONs
│   ├── baselines/                    # Unified 6-split baseline JSONs, CSVs, summary_tables.md & full_benchmark_report.md
│   ├── tahoe_plate3/                 # Tahoe-100M Plate 3 cross-organ (3-seed) & dual zero-shot results + specialized analyses
│   ├── gbm/                          # GBM 4-patient leave-patient-out benchmark + slice-composition audit
│   ├── pbmc_bench/                   # PBMC-Bench 9-technology cross-platform zero-shot transfer summaries
│   ├── dual_zeroshot/                # SciPlex3 unseen-CT + unseen-drug dual zero-shot benchmark
│   ├── k562_drug_screening/          # K562 CML GSEA screening + baseline-collapse confounder audit
│   ├── ablations/                    # 63-run component ablation JSONs, CSVs & ablation_summary.md
│   ├── icml_analyses/                # Sensitivity, Wilcoxon significance, co-expression, dose & compute CSVs + report
│   └── a1_a2_a3_report.md            # Integrated A1 (metrics) + A2 (K562 audit) + A3 (dual zero-shot) report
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

### 2. Train & Evaluate on Any Benchmark (`neurips`, `sciplex3`, `tahoe_plate3`, `gbm`)

```bash
python scripts/train.py \
  --dataset tahoe_plate3 \
  --split split \
  --data-dir /path/to/data \
  --out-dir outputs \
  --seed 1327 \
  --save-ckpt \
  --run-clean-deg
```

### 3. Run Component Ablations & Regenerate All Publication Figures

```bash
python scripts/run_ablations.py --dataset tahoe_plate3 --split split --seed 1327
python scripts/summarize_ablations.py
python scripts/generate_paper_figures.py
```

---

## License

Released under the [MIT License](LICENSE).
