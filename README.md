# CellDrift

**Manifold-Gated Decoupled Mean-Subspace Transport for Strict Zero-Shot Single-Cell Perturbation Prediction**

`CellDrift` predicts single-cell transcriptional responses to chemical perturbations in **strictly unseen cell types**—without leaking out-of-distribution (OOD) control cells during training, without collapsing single-cell heterogeneity, and with **zero loss-balancing hyperparameters**.

---

## Why CellDrift?

Auditing standard single-cell perturbation transfer benchmarks (NeurIPS 2023 PBMC & SciPlex3) exposes four structural failure modes in existing conditional autoencoder / latent-alignment approaches:

1. **Control Leakage**: Official dataset splits often place 75%–80% of OOD cell-type control cells inside `train`. Models that reconstruct expression solely from foundation embeddings suffer catastrophic collapse when leaked OOD controls are removed under strict zero-shot evaluation.
2. **Single-Cell Heterogeneity Collapse**: Conditioning on group-averaged foundation embeddings collapses within-population standard deviation by 96%–100% (`median(std_pred / std_true) ≈ 0.00–0.04`).
3. **Jensen Distortion & ReLU Dead-Zone Drift**: Applying `ReLU(x0 + delta)` directly to sparse zero-inflated cells introduces Jensen's inequality bias ($\mathbb{E}[\mathrm{ReLU}(x_0 + \delta)] > \mathrm{ReLU}(\mu_0 + \delta)$) and ReLU dead-zones on silenced genes, inflating negative predictions by 4×–7× and severely damaging upregulated gene prediction (`UpReg-25` sign accuracy drops to 17%–40%).
4. **Zero-Dropout DEG Benchmark Artifacts**: On sparse cell types (`Treg`, `K562`, `CD8+ T`), 90%–95% of Wilcoxon top-50 DEGs have near-zero treated means ($\mu_{\text{treat}} < 0.01$). A **drug-blind** shrinkage heuristic ($\hat{x} = 0.5 x_{\text{ctrl}}$) scores `Pearson-Δ_de = 0.67–0.69` on those splits while scoring `0%` sign accuracy on genuinely upregulated genes.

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

## Key Benchmark Results (Strict Zero-Shot, 0 OOD Control Leakage)

### 1. Full 6-Split × 3-Seed Summary (`seeds = 1327, 42, 2025`)

| Split | OOD Cell Types | R² ↑ | R²_de ↑ | MSE_de ↓ | Pearson-Δ_de ↑ | Sinkhorn ↓ | Energy ↓ | SC Var Ratio (≈1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `neurips_split` | Myeloid + Treg | 0.9274 | 0.2181 | 0.7481 | `0.3409 ± 0.0015` | `68.65 ± 0.08` | 3.332 | **0.92** |
| ↳ Distant Lineage | **Myeloid** | — | **0.8103** | **1.0364** | **`0.4426 ± 0.0081`** | `59.60 ± 0.08` | — | **0.97** |
| `neurips_split2` | **B + CD4+ T** | 0.9758 | **0.9098** | **0.3152** | **`0.7681 ± 0.0040`** | **`49.54 ± 0.13`** | **0.613** | **0.91** |
| `neurips_split3` | NK + CD8+ T | 0.9590 | 0.4586 | 0.3051 | `0.5661 ± 0.0019` | `36.79 ± 0.17` | 1.386 | **0.90** |
| `sciplex3_split` | A549 | 0.9715 | 0.5888 | 0.0171 | `0.2999 ± 0.0046` | **`1.19 ± 0.00`** | 0.146 | 0.89 |
| `sciplex3_split2` | K562 | 0.9573 | 0.2307 | 0.0086 | `0.1826 ± 0.0013` | **`0.76 ± 0.00`** | 0.154 | **0.92** |
| `sciplex3_split3` | MCF7 | 0.9766 | 0.7461 | 0.0176 | `0.3974 ± 0.0065` | `1.07 ± 0.00` | 0.124 | 0.60 |

### 2. Artifact-Free Upregulated DEG Audit (`UpReg-25`: Top-25 Upregulated Genes)

Under `UpReg-25` (where negative-bias/zero-collapse shortcuts fail with `0%` sign accuracy), `CellDrift` achieves the **#1 Pearson-Δ across all 3 SciPlex3 cell lines** (surpassing both Naive Additive and leaked autoencoders) and outperforms leaked autoencoders on `neurips_split2` (`B + CD4+ T`) while preserving 90%+ single-cell variance:

| Split (OOD) | Drug-Blind `0.5×` | Naive Additive | **CellDrift (Strict Zero-Shot)** |
|---|---:|---:|---:|
| `neurips_split` (Myeloid + Treg) | `-0.043` (0% sign) | `0.157` (64%) | `0.136` (62%, MSE `1.89`, `sc=0.92`) |
| `neurips_split2` (B + CD4+ T) | `-0.055` (0% sign) | `0.372` (83%) | `0.218` (78%, MSE `0.63`, Sinkhorn `73.6`) |
| `neurips_split3` (NK + CD8+ T) | `-0.107` (0% sign) | `0.219` (67%) | `0.189` (65%, MSE `1.20`, `sc=0.89`) |
| `sciplex3_split` (A549) | `-0.352` (0% sign) | `0.251` | **`0.301`** (**#1**, `sc=0.90`) |
| `sciplex3_split2` (K562) | `-0.394` (0% sign) | `0.261` | **`0.293`** (**#1**, `sc=0.91`) |
| `sciplex3_split3` (MCF7) | `-0.520` (0% sign) | `0.313` | **`0.325`** (**#1**, `sc=0.80`) |

Full per-run JSON metrics and 5-protocol DEG audit outputs are archived under [`results/`](results/).

---

## Repository Structure

```text
CellDrift/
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
│   └── summarize_results.py  # Multi-seed table aggregator
├── results/                  # Verified 6-split x 3-seed JSONs and 5-protocol audit JSON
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
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Unit Tests

```bash
pytest -v
```

### 3. Train & Evaluate on a Single Split (Strict Zero-Shot)

Place preprocessed `.h5ad` datasets and RDKit `.parquet` drug descriptors under `data/` (or pass `--h5ad` / `--drug-emb` explicitly):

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
