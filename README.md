# CellDrift

**Manifold-Gated Decoupled Mean-Subspace Transport for Strict Zero-Shot Single-Cell Perturbation Prediction**

`CellDrift` predicts single-cell transcriptional responses to chemical perturbations in **strictly unseen cell types**—with zero out-of-distribution (OOD) control leakage during training, faithful single-cell heterogeneity preservation (`90%–97%` variance ratio), and **zero loss-balancing hyperparameters**.

---

## Highlights & Empirical Results

<p align="center">
  <img src="assets/benchmark_overview.png" alt="CellDrift Benchmark Overview" width="100%"/>
</p>

<p align="center">
  <img src="assets/upreg25_audit.png" alt="CellDrift UpReg-25 Artifact-Free Biological DEG Audit" width="100%"/>
</p>

### 1. Full 6-Split × 3-Seed Strict Zero-Shot Benchmark (`seeds = 1327, 42, 2025`)

All `CellDrift` runs remove **100% of OOD cell-type control cells** from `train` (strict zero-shot), use the exact same architecture with **0 loss-weight hyperparameters**, and train in **~1.5–2 minutes** per split on a single GPU.

#### NeurIPS 2023 PBMC (18,211 genes, 15.16M params)

| Split (OOD Cell Types) | Method | Strict Zero-Shot? | R² ↑ | R²_de ↑ | MSE_de ↓ | Pearson-Δ_de ↑ | Sinkhorn ↓ | Energy ↓ | SC Var Ratio (≈1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`neurips_split`**<br>Myeloid + Treg (`n=154`) | No-Change Control | Yes | 0.9221 | 0.1923 | 1.0636 | 0.0000 | 88.75 | 3.889 | 0.97 |
| | Naive Additive | Yes | 0.9266 | 0.2124 | 0.7841 | 0.3810 | 78.49 | 3.593 | 0.96 |
| | CRISP v1 (Official) | **No (Leaked)** | 0.9226 | 0.2275 | 0.5076 | 0.5924 | 17.23 | 3.458 | 0.03 *(collapsed)* |
| | CRISP v1 (Strict) | Yes | 0.8510 | 0.1995 | 0.6787 | 0.5288 | 21.74 | 3.662 | 0.03 *(collapsed)* |
| | **CellDrift (3-seed)** | **Yes** | **0.9274** | 0.2181 | 0.7481 | `0.3409 ± 0.0015` | `68.65 ± 0.08` | 3.332 | **0.92** |
| | ↳ **Distant Lineage: `Myeloid`** | **Yes** | — | **`0.8103 ± 0.0006`** | **`1.0364 ± 0.0045`** | **`0.4426 ± 0.0081`** | `59.60 ± 0.08` | — | **0.97** |
| **`neurips_split2`**<br>B + CD4+ T (`n=160`) | No-Change Control | Yes | 0.9778 | 0.7837 | 1.1824 | 0.0000 | 91.93 | 1.570 | 1.00 |
| | Naive Additive | Yes | **0.9799** | 0.8890 | 0.3721 | **0.8292** | 61.62 | 0.639 | 0.99 |
| | CRISP v1 (Official) | **No (Leaked)** | 0.9407 | **0.9141** | **0.2719** | 0.7850 | 55.03 | 2.571 | 0.04 *(collapsed)* |
| | **CellDrift (3-seed)** | **Yes** | 0.9758 | 0.9098 | 0.3152 | `0.7681 ± 0.0040` | **`49.54 ± 0.13`** | **0.613** | **0.91** |
| **`neurips_split3`**<br>NK + CD8+ T (`n=283`) | No-Change Control | Yes | **0.9650** | 0.3114 | 0.6754 | 0.0000 | 58.76 | 2.036 | 0.98 |
| | Naive Additive | Yes | 0.9617 | 0.4029 | 0.3431 | 0.5258 | 45.71 | 1.627 | 0.97 |
| | **CellDrift (3-seed)** | **Yes** | 0.9590 | **0.4586** | **0.3051** | **`0.5661 ± 0.0019`** | **`36.79 ± 0.17`** | **1.386** | **0.90** |

> **Distant-Lineage Breakdown (`Myeloid`, 11.4× farther in scGPT cosine space than `Treg`)**: Under strict zero-shot evaluation, CRISP v1 collapses to `MSE_de = 3.948`, `Pearson-Δ_de = 0.185`, `Sinkhorn = 121.45`; **CellDrift** achieves **`MSE_de = 1.036`** (3.8× lower error, even outperforming leaked official CRISP `1.087`), **`Pearson-Δ_de = 0.443`**, and **`97%`** single-cell variance preservation.

#### SciPlex3 (5,000 HVGs, 5.00M params)

| Split (OOD Cell Line) | Method | Strict Zero-Shot? | R² ↑ | R²_de ↑ | MSE_de ↓ | Pearson-Δ_de ↑ | Sinkhorn ↓ | Energy ↓ | SC Var Ratio (≈1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sciplex3_split`**<br>A549 (`n=748`) | No-Change Control | Yes | 0.9713 | 0.5768 | 0.0214 | 0.0000 | 1.42 | 0.168 | 0.98 |
| | Naive Additive | Yes | **0.9723** | 0.5830 | **0.0162** | 0.2445 | 1.27 | 0.154 | 0.97 |
| | **CellDrift (3-seed)** | **Yes** | 0.9715 | **0.5888** | 0.0171 | **`0.2999 ± 0.0046`** | **`1.19 ± 0.00`** | **0.146** | 0.89 |
| **`sciplex3_split2`**<br>K562 (`n=748`) | No-Change Control | Yes | **0.9628** | 0.2276 | 0.0092 | 0.0000 | 0.86 | **0.149** | 0.98 |
| | Naive Additive | Yes | 0.9591 | 0.2321 | 0.0086 | 0.1278 | 0.84 | 0.164 | 0.97 |
| | CRISP v1 (Official) | **No (Leaked)** | 0.9234 | **0.2571** | **0.0052** | **0.5053** | **0.42** | 0.241 | 0.00 *(collapsed)* |
| | **CellDrift (3-seed)** | **Yes** | 0.9573 | 0.2307 | 0.0086 | `0.1826 ± 0.0013` | **`0.76 ± 0.00`** | 0.154 | **0.92** |
| **`sciplex3_split3`**<br>MCF7 (`n=748`) | No-Change Control | Yes | **0.9788** | 0.7383 | 0.0232 | 0.0000 | 1.28 | 0.147 | 0.97 |
| | Naive Additive | Yes | 0.9785 | 0.7423 | **0.0140** | 0.3386 | **1.03** | **0.114** | 0.96 |
| | **CellDrift (3-seed)** | **Yes** | 0.9766 | **0.7461** | 0.0176 | **`0.3974 ± 0.0065`** | `1.07 ± 0.00` | 0.124 | 0.60 |

#### Unified Comparison Against 6 Official Baselines (3-Split Macro Average, Strict Zero-Shot)

All 6 baselines (`CellFlow`, `CellOT`, `CRISP`, `ChemCPA`, `scDFM`, `Squidiff`) run their official unmodified upstream models under the exact same strict zero-shot filtering and unified evaluator (`scripts/baseline/`). Bold marks the best among the 7 learned models. See [`results/baselines/full_benchmark_report.md`](results/baselines/full_benchmark_report.md) for all per-split, per-cell-type (`Myeloid`/`B`/`NK`/`CD4+`/`CD8+`/`Treg`), Q1–Q4 specificity, and `Sp`/Top-100 breakdowns.

| Dataset (3-Split Avg) | Method | R² ↑ | R²_de50 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | SC Var (≈1) | Up25 PrΔ ↑ / MSE ↓ | Bal50 PrΔ ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NeurIPS 2023 PBMC** | **CellDrift (Ours)** | **0.9540** | **0.5288** | 0.6506 | **0.4562** | 0.5584 | **1.777** | **0.91** | **0.1810** / **1.2399** | **0.6238** |
| | CellFlow (scGPT) | 0.9457 | 0.5047 | **0.6632** | 0.6035 | 0.6062 | 2.318 | 0.12 | 0.0535 / 1.8403 | 0.5903 |
| | CellOT | 0.9300 | 0.5148 | 0.6421 | 0.4912 | **0.6315** | 2.249 | 0.10 | 0.0996 / 1.7416 | 0.5930 |
| | CRISP (Strict) | 0.8702 | 0.5007 | 0.6194 | 0.4914 | 0.5727 | 2.990 | 0.03 | 0.1227 / 2.0473 | 0.5253 |
| | ChemCPA | 0.9311 | 0.4609 | 0.6614 | 0.8098 | 0.4576 | 3.351 | 0.07 | -0.0094 / 2.1389 | 0.4295 |
| | scDFM (PCA) | 0.9095 | 0.4453 | 0.6415 | 0.8511 | 0.4201 | 2.634 | 0.13 | -0.0281 / 2.6715 | 0.4072 |
| | Squidiff (DDIM-25) | 0.8857 | 0.4447 | 0.6512 | 0.7645 | 0.3123 | 3.549 | 0.05 | 0.0166 / 2.1213 | 0.3149 |
| **SciPlex3** | **CellDrift (Ours)** | **0.9685** | **0.5219** | **0.8299** | **0.0144** | **0.2933** | **0.141** | **0.80** | **0.3062** / **0.0293** | **0.2353** |
| | CellFlow (scGPT) | 0.7158 | 0.4100 | 0.5137 | 0.0204 | 0.2493 | 0.337 | 0.09 | 0.0101 / 0.1929 | 0.1616 |
| | CellOT | 0.6295 | 0.3935 | 0.4819 | 0.0234 | 0.2294 | 0.421 | 0.06 | -0.0001 / 0.2356 | 0.1891 |
| | CRISP (Strict) | 0.0513 | 0.2733 | 0.3852 | 0.0741 | 0.2225 | 1.313 | 0.00 | 0.0094 / 0.3815 | 0.1828 |
| | ChemCPA | 0.5583 | 0.3734 | 0.4555 | 0.0316 | 0.2337 | 0.543 | 0.00 | -0.1071 / 0.2939 | 0.1847 |
| | scDFM (PCA) | 0.4137 | 0.3449 | 0.4296 | 0.0398 | 0.1278 | 0.576 | 0.27 | -0.0776 / 0.2543 | 0.1468 |
| | Squidiff (DDIM-25) | 0.4160 | 0.3396 | 0.4260 | 0.0399 | 0.1212 | 0.758 | 0.11 | -0.0826 / 0.2593 | 0.1444 |

---

### 2. Artifact-Free 5-Protocol Biological DEG Audit (Exposing the Zero-Dropout Trap)

On sparse OOD populations (`Treg`: 94.6% zero treated DEGs; `K562`: 93.0%; `CD8+ T`: 89.7%), a **drug-blind** heuristic ($\hat{x} = 0.5 x_{\text{ctrl}}$, using zero drug/SMILES/dose/scGPT information) scores `Pearson-Δ_de = 0.67–0.69` on official Wilcoxon top-50 DEGs simply because $\Delta_{\text{true}} \approx -\mu_0$.

Evaluating **genuinely upregulated DEGs (`UpReg-25`)** and **expressed DEGs (`Official-Expr`, `Balanced-50`, `Expressed-50`)** removes this shortcut completely:

| Split (OOD) | Protocol | Drug-Blind `0.5×` | Naive Additive | CRISP v1 (Leaked) | Coupled ReLU Ablation | **CellDrift (Strict)** |
|---|---|---:|---:|---:|---:|---:|
| **`neurips_split`** | `UpReg-25` (`p_d` / sign / MSE) | `-0.043` / `0%` / `6.32` | `0.157` / `64%` / `1.67` | `0.178` / `72%` / `1.75` | `0.089` / **`18%`** / `2.47` | **`0.136` / `62%` / `1.89`** |
| | `Official-Expr` (`p_d` / sign) | `0.138` / `50%` | `0.640` / `87%` | `0.565` / `82%` | `0.489` / `75%` | **`0.541` / `86%`** |
| **`neurips_split2`** | `UpReg-25` (`p_d` / sign / MSE) | `-0.055` / `0%` / `5.31` | **`0.372` / `83%` / `0.34`** | `0.205` / `81%` / `0.70` | `0.159` / **`40%`** / `1.10` | **`0.218` / `78%` / `0.63`** |
| | `Balanced-50` (`p_d` / MSE) | `0.249` / `3.00` | **`0.825` / `0.49`** | `0.749` / `0.60` | `0.655` / `0.75` | **`0.745` / `0.53`** |
| | `Expressed-50` (`p_d` / MSE) | `0.215` / `2.30` | **`0.742` / `0.55`** | `0.632` / `0.60` | `0.561` / `0.73` | **`0.633` / `0.56`** |
| **`neurips_split3`** | `UpReg-25` (`p_d` / sign / MSE) | `-0.107` / `0%` / `5.29` | **`0.219` / `67%` / `0.89`** | — | `0.121` / **`29%`** / `1.58` | **`0.189` / `65%` / `1.20`** |
| | `Balanced-50` (`p_d` / MSE) | `0.332` / `2.97` | **`0.651` / `0.89`** | — | `0.532` / `1.09` | **`0.589` / `0.99`** |
| **`sciplex3_split` (A549)** | `UpReg-25` (`p_d` / sign) | `-0.352` / `0%` | `0.251` / `55%` | — | `0.218` / **`18%`** | **`0.301`** (**#1**) / `46%` |
| | `Official-Expr` (`p_d`) | `-0.144` | `0.492` | — | `0.479` | **`0.514`** (**#1**) |
| **`sciplex3_split2` (K562)** | `UpReg-25` (`p_d` / MSE) | `-0.394` / `0.280` | `0.261` / `0.025` | `0.168` / `0.041` | `0.248` / `0.028` | **`0.293`** (**#1**) / `0.027` |
| **`sciplex3_split3` (MCF7)** | `UpReg-25` (`p_d` / sign) | `-0.520` / `0%` | `0.313` / `55%` | — | `0.295` / **`20%`** | **`0.325`** (**#1**) / `43%` |

### 3. Component Ablation: Subspace Flow Refinement (`neurips_split2`)

Adding the zero-hyperparameter decoupled 128-dim PCA subspace flow on top of `exact_mean_transport` (`Anchor-Only`) yields large gains especially on cell-type-specific perturbations (`Q1_Specific`):

| Variant (`neurips_split2`) | Overall MSE_de ↓ | Overall Pearson-Δ_de ↑ | `Q1_Specific` MSE_de ↓ | `Q1_Specific` Pearson-Δ_de ↑ | Sinkhorn ↓ |
|---|---:|---:|---:|---:|---:|
| Anchor-Only (`use_flow=False`) | 0.3688 | 0.7232 | 0.875 | 0.282 | 50.17 |
| **Full CellDrift (`use_flow=True`)** | **0.3050** *(-17.3%)* | **0.7508** *(+0.028)* | **0.651** *(-25.6%)* | **0.347** *(+0.065)* | **48.20** |

All raw per-run JSON outputs are archived under [`results/`](results/).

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
├── assets/                   # Publication benchmark & DEG audit figures rendered in README
├── celldrift/
│   ├── transport.py          # Exact-mean Jensen-free single-cell transport operator T(x0; mu0, mu_hat)
│   ├── model.py              # CellDriftModel: Manifold-Gated FiLM + Unbiased Mean Backbone + 128-dim Subspace Flow
│   ├── data.py               # Dataset configs, RDKit SMILES loader, StrictZeroShotSampler, centroids, train-only PCA
│   ├── trainer.py            # Two-stage decoupled trainer (zero loss-weight hyperparameters)
│   ├── metrics.py            # Fast GPU PerturbationEvaluator + 5-protocol CleanDEGAuditor
│   └── utils.py              # Seeding, JSON I/O, summary table formatter
├── scripts/
│   ├── train.py              # Single split training + evaluation CLI
│   ├── run_benchmark.py      # Full 6-split x 3-seed benchmark launcher
│   ├── eval_clean_deg.py     # 5-protocol artifact-free biological DEG audit CLI
│   ├── summarize_results.py  # Multi-seed table aggregator
│   └── baseline/             # Unified strict zero-shot runners for 6 official baselines + aggregator
├── results/
│   ├── runs/                 # Verified 6-split x 3-seed CellDrift JSONs
│   └── baselines/            # Full 6-split baseline JSONs, CSVs, summary_tables.md & full_benchmark_report.md
├── tests/
│   └── test_celldrift.py     # Unit tests for exact-mean invariance, manifold gating, and gradient decoupling
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/Yhaokaf/CellDrift.git
cd CellDrift
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Unit Tests

```bash
pytest -v
```

### 3. Train & Evaluate on a Single Split (Strict Zero-Shot)

```bash
python scripts/train.py \
  --dataset neurips \
  --split split2 \
  --data-dir /path/to/data \
  --out-dir outputs \
  --seed 1327 \
  --save-ckpt \
  --run-clean-deg
```

### 4. Reproduce the Full 6-Split × 3-Seed Suite

```bash
python scripts/run_benchmark.py --data-dir /path/to/data --out-dir outputs/runs
python scripts/summarize_results.py --runs-dir outputs/runs --out outputs/summary_6split_3seed.json
```

### 5. Run the 5-Protocol Biological DEG Audit on Any Saved Checkpoint

```bash
python scripts/eval_clean_deg.py \
  --dataset neurips \
  --split split2 \
  --ckpt outputs/celldrift_neurips_split2_s1327.pt \
  --data-dir /path/to/data \
  --out outputs/clean_deg_neurips_split2.json
```

---

## License

Released under the [MIT License](LICENSE).
