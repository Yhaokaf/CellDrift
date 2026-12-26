# CellDrift Unified Baseline Benchmark Suite

This directory provides reproducible, strictly unified training and evaluation runners for all 6 baseline methods alongside CellDrift on **NeurIPS 2023 PBMC** (18,211 genes; `split`, `split2`, `split3`) and **SciPlex3** (5,000 HVGs; `split`, `split2`, `split3`).

## Unified Evaluation Protocol

Every baseline is evaluated through the **exact same unmodified CellDrift evaluators** (`celldrift.metrics.PerturbationEvaluator` and `celldrift.metrics.CleanDEGAuditor`):

1. **Strict Zero-Shot Split Rule (Zero OOD Control Leakage)**:
   - For every split (`split`, `split2`, `split3`), **100% of cells belonging to OOD cell types** (including leaked OOD control cells tagged `split == "train"` in official resplit files) are removed before training, PCA fitting, and normalization.
   - Pass `--allow-ood-ctrl-leak` only when explicitly reproducing official leaked CRISP v1.
2. **Identical Chemical Descriptors**:
   - All drug-conditioned models (`CellDrift`, `CRISP`, `ChemCPA`, `Squidiff`, `scDFM`, `CellFlow`) use the exact same canonical-SMILES RDKit descriptor matrices (`rdkit2D_embedding_lincs_nips.parquet` / `embeddings_lincs_sciplex3.parquet`).
3. **Unified Main Metrics (`PerturbationEvaluator`)**:
   - Both `iid` and `ood` splits, per-cell-type (`ood_by_ct`), and Q1–Q4 cell-type specificity (`ood_by_specificity`).
   - Population & delta metrics: `r2score`, `r2score_de`, `r2score_de_raw`, `r2_delta_de_med`, `pearson`, `pearson_de`, `mse`, `mse_de`, `pearson_delta`, `pearson_delta_de`, `sign_acc_de`, `sign_acc_top20`, `shrink_de_med`.
   - Single-cell heterogeneity & distribution metrics: `var_ratio_all_med`, `var_ratio_de_med`, GPU `geomloss` `sinkhorn_de` (`blur=0.05`, up to 512 cells) and `energy_de`.
4. **Unified 5-Protocol Clean Biological DEG Audit (`CleanDEGAuditor`)**:
   - `official_50`, `official_expr`, `upreg_25`, `balanced_50`, `expressed_50` + `sc_var_med`.

## Baseline Inventory & Environments

| Baseline | Runner Script | Source Repository | Python Environment | Zero-Shot Adaptation |
|---|---|---|---|---|
| **CellFlow** (OTFM) | `run_cellflow.py` | `/home1/lihx/bacdiff/baseline/CellFlow` | `/home/lihx/anaconda3/envs/cellflow/bin/python` (auto-eval via `concert`) | Train-only 100-PC space + continuous `X_scGPT` cell-type reps (`sample_covariate_reps`) |
| **scDFM** (ICLR 2026) | `run_scdfm.py` | `/home/lihx/concert/baseline/scDFM` | `/home/lihx/anaconda3/envs/concert/bin/python` | Official `OriginModel` (DiffPerceiver) + CondOT + multi-sigma MMD on train-only 128-PC tokens (`--repr pca`) or chunked gene tokens (`--repr gene`) |
| **ChemCPA** (`ComPert`) | `run_chemcpa.py` | `/home/lihx/concert/baseline/chemCPA` | `/home/lihx/anaconda3/envs/concert/bin/python` | Amortized RDKit doser + `num_covariates=[0]` (basal cell state via `encoder(genes)`) |
| **Squidiff** (Nat. Methods 2025) | `run_squidiff.py` | `/home/lihx/fm/bacdiff/baseline/Squidiff` | `/home/lihx/anaconda3/envs/concert/bin/python` | Full-gene `MLPModel` + `EncoderMLPModel` conditioned on paired control + RDKit/dose, DDIM sampling |
| **CRISP** (`PertAE`) | `run_crisp.py` | `/home1/lihx/CRISP` | `/home/lihx/anaconda3/envs/concert/bin/python` | Official `CRISP.trainer.Trainer` with strict OOD control removal (`--allow-ood-ctrl-leak` for leaked v1) |
| **CellOT** (Nat. Methods 2023) | `run_cellot.py` | `/home/lihx/concert/baseline/cellot` | `/home/lihx/anaconda3/envs/concert/bin/python` | Per-perturbation ICNN Kantorovich dual OT maps in strict train-only 50-PC space |

## Quickstart Commands

### Run a Single Baseline

```bash
# PyTorch baselines (CRISP, ChemCPA, CellOT, Squidiff, scDFM)
CUDA_VISIBLE_DEVICES=0 /home/lihx/anaconda3/envs/concert/bin/python \
  scripts/baseline/run_scdfm.py --dataset neurips --split split --seed 1327

# CellFlow (runs JAX training/inference in `cellflow` env, then auto-evaluates via `concert` env)
CUDA_VISIBLE_DEVICES=0 /home/lihx/anaconda3/envs/cellflow/bin/python \
  scripts/baseline/run_cellflow.py --dataset neurips --split split --seed 1327
```

### Orchestrate Multiple Baselines & Splits

```bash
# Dry-run to inspect commands
/home/lihx/anaconda3/envs/concert/bin/python scripts/baseline/run_all_baselines.py \
  --splits neurips:split --seeds 1327 --dry-run

# Run all 6 baselines + reference baselines on one split
/home/lihx/anaconda3/envs/concert/bin/python scripts/baseline/run_all_baselines.py \
  --gpu 0 --splits neurips:split --seeds 1327

# Full 6-split x 3-seed benchmark
/home/lihx/anaconda3/envs/concert/bin/python scripts/baseline/run_all_baselines.py \
  --gpu 0
```

### Aggregate Unified Comparison Tables

```bash
/home/lihx/anaconda3/envs/concert/bin/python scripts/baseline/summarize_baselines.py
```

Outputs `summary_tables.md`, `summary_main.csv`, `summary_clean_deg.csv`, and `summary_all.json` under `results/baselines/`.
