# PertLift v3 — Engineering & Reproducibility Walkthrough

This walkthrough documents all code modules, verification tests, nested calibration datasets, evaluation sweeps, and figure generation pipelines built for **PertLift v3 (Section 7: Out-of-Context Reliability Calibration)**, while keeping PertLift v2 and `results/baselines_native/` completely unmodified.

---

## 1. New Library Modules & Unit Tests

1. **[`celldrift/reliability.py`](../../celldrift/reliability.py)**
   - Exact output-space quadratic risk geometry (`compute_group_geometry`, `eval_alpha_mse`, `solve_pooled_oracle_alpha`).
   - Multi-granularity Oracle decomposition (`compute_oracle_hierarchy`: Global, Context, Drug, Drug-Dose, Context×Drug) and exploratory PCA block-subspace Oracle (`compute_subspace_oracle`).
   - Unweighted & correction-energy-weighted two-way variance decomposition (`variance_decomposition_two_way`).
   - Confound-free strict shared/ungated extraction (`encode_strict_components`), Version I linear output-space shrinkage (`output_space_shrinkage`), and Version II internal FiLM gating (`predict_internal_gated`) with all 4 Section 14 Flow post-processing modes (`none`, `residual_center`, `exact_mean_recal`, `simplex_proj` via exact vectorized bisection `nonnegative_simplex_mean_projection`).
   - Leak-free `ReliabilityFeatureExtractor` (scGPT cell/centroid/kNN/density, train-only PCA-50/128 expression & regularized Mahalanobis, MMD/W2/CovFrob distributional distances, drug Morgan/RDKit/train-consistency with Tanimoto-kNN unseen-drug fallback, and inference-only prediction features).

2. **[`celldrift/calibration.py`](../../celldrift/calibration.py)**
   - `CalibrationScaler` (non-negative scaling preserving zero-distance origin for monotone distance gates).
   - All 4 Section 8 calibration losses (`direct_risk`, `oracle_regression`, `energy_weighted_regression`, `normalized_excess_risk`) plus Version II `internal_spline_risk`.
   - Gate hierarchy `A1`–`A6` (`GlobalShrinkageGate`, `MonotoneLinearDistanceGate`, `FactorizedReliabilityGate`, `LightweightMonotoneNonlinearGate`) enforcing $\alpha \in [0, 1]$ and $\partial \alpha / \partial D_j \le 0$ via softplus weights.
   - Deterministic Adam + L-BFGS solver (`fit_reliability_gate`) and strict group-CV regularization selector (`select_l2_via_inner_cv`).

3. **[`tests/test_reliability.py`](../../tests/test_reliability.py)** — 11 automated tests covering all Section 15 invariants (plus 4 original tests in `tests/test_celldrift.py`; **15/15 PASS**):
   - `test_1_alpha_range_across_all_gates`
   - `test_2_and_3_alpha_zero_recovers_shared_and_one_recovers_full`
   - `test_4_distance_monotonicity_constraint`
   - `test_5_global_optimal_shrinkage_closed_form`
   - `test_6_output_space_risk_identity`
   - `test_7_unseen_drug_feature_fallback`
   - `test_8_inner_outer_split_non_leakage`
   - `test_9_mean_preserving_transport_and_simplex_projection`
   - `test_10_zero_correction_vector_stability`
   - `test_11_drug_ooc_val_features_non_leakage`

---

## 2. End-to-End Pipeline & Reproducible Commands

All commands below were executed using `/home/lihx/anaconda3/envs/concert/bin/python` with `OMP_NUM_THREADS=4` (GPU jobs) / `OMP_NUM_THREADS=2` (CPU eval workers).

### Step A — Outer Feature & Prediction Cache Extraction (55 Caches)
```bash
# All existing 3-seed checkpoints across tahoe_rep:split2, tahoe_clean3 (5 folds),
# tahoe_crossplate (split_newdrug, split_dual_f2), sciplex3 (3 folds), neurips (3 folds), gbm (4 folds)
python scripts/fairness_audit/extract_reliability_features.py \
    --dataset tahoe_clean3 --splits split split2 split3 split4 split5 --seeds 1327 42 2025 --device cuda:0
```
*Output:* `outputs/section7_reliability/caches/{dataset}_{split}_s{seed}/{features.parquet, internal_film_grid.npz, vectors.npz, meta.json}`. Every checkpoint's split hash was verified against `protocol.contract()` via `protocol.verify()`.

### Step B — Phase 1 Oracle Decomposition & Feature Analysis
```bash
python scripts/fairness_audit/analyze_reliability_oracle.py
```
*Output:* `results/section7_reliability/tables/phase1_*.csv` and `results/section7_reliability/diagnostics/phase1_diagnostics.json`.

### Step C — Phase 3 Strict Nested Leave-One-Context-Out (LOCO) Calibration (20 OOC Datasets)
```bash
# Example: tahoe_clean3 fold 1 (4 inner organ folds, strictly inside outer train!)
python scripts/fairness_audit/build_ooc_calibration_data.py \
    --dataset tahoe_clean3 --split split --seed 1327 --n-folds 4 --device cuda:0

# Locked confirmatory split trained strictly under outputs/section7_reliability/checkpoints/
python scripts/fairness_audit/train_locked_split.py --dataset tahoe_rep --split split --seed 1327 --device cuda:5
python scripts/fairness_audit/extract_reliability_features.py --dataset tahoe_rep --splits split --seeds 1327 --ensemble-seeds 1327 --device cuda:5
python scripts/fairness_audit/build_ooc_calibration_data.py --dataset tahoe_rep --split split --seed 1327 --n-folds 4 --device cuda:5
```
*Built OOC datasets (`outputs/section7_reliability/ooc_calibration/`):*
- `tahoe_rep_split2_s{1327,42,2025}` (`n=5,036` each)
- `tahoe_rep_split_s1327` (`n=5,349`, locked confirmatory split)
- `tahoe_clean3_{split..split5}_s1327` (`n=16,027 / 14,986 / 16,198 / 14,993 / 13,692`)
- `tahoe_crossplate_split_newdrug_s1327` (`n=26,249`, all 4 regimes)
- `tahoe_crossplate_split_dual_f2_s1327` (`n=21,128`, all 4 regimes)
- `sciplex3_{split..split3}_s1327` (`n=1,720` each, 2 inner folds)
- `neurips_{split..split3}_s1327` (`n=636 / 628 / 470`, 4 inner folds)
- `gbm_{split1..4}_s1327` (`n=21 / 21 / 21 / 24`, 4 inner folds)

### Step D — Phase 4 Full Evaluation & Ablation Sweep (290 Runs)
```bash
python scripts/fairness_audit/run_section7_eval_sweep.py --suite tahoe_rep --workers 2
python scripts/fairness_audit/run_section7_eval_sweep.py --suite tahoe_rep_locked --workers 2
python scripts/fairness_audit/run_section7_eval_sweep.py --suite tahoe_clean3 --workers 6
python scripts/fairness_audit/run_section7_eval_sweep.py --suite tahoe_crossplate --workers 4
python scripts/fairness_audit/run_section7_eval_sweep.py --suite cross_dataset --workers 6
```
*Output:* `outputs/section7_reliability/predictions/*_{summary.csv, per_group.parquet, permutations.csv, cal_info.json}`.

### Step E — Section 14 Zero-Retraining Flow Post-Hoc & Single-Cell Diagnostics
```bash
python scripts/fairness_audit/run_section14_flow_diagnostics.py \
    --dataset tahoe_rep --split split2 --seed 1327 \
    --per-group-parquet outputs/section7_reliability/predictions/tahoe_rep_split2_s1327_output_space_refB_de50_unseen_ctx_only_per_group.parquet \
    --cal-method A4_drug_struct_only --max-groups 600 --device cuda:1 \
    --out-csv results/section7_reliability/tables/section14_flow_diagnostics_tahoe_rep_split2_s1327.csv

python scripts/fairness_audit/run_section14_flow_diagnostics.py \
    --dataset tahoe_clean3 --split split --seed 1327 \
    --per-group-parquet outputs/section7_reliability/predictions/tahoe_clean3_split_s1327_output_space_refB_de50_unseen_ctx_only_per_group.parquet \
    --cal-method A4_drug_aware --max-groups 600 --device cuda:5 \
    --out-csv results/section7_reliability/tables/section14_flow_diagnostics_tahoe_clean3_split_s1327.csv
```

### Step F — Phase 5 Statistical Aggregation & ICML Figures 2–4
```bash
python scripts/fairness_audit/analyze_reliability_statistics.py
python scripts/fairness_audit/plot_reliability_figures.py --figs 2 3 4
```

---

## 3. Verification Checklist

- [x] **Zero modification** to PertLift v2 core files (`celldrift/{model,trainer,transport,data,metrics}.py`) and `results/baselines_native/`.
- [x] **15/15 unit tests passing** (`tests/test_celldrift.py` 4/4 + `tests/test_reliability.py` 11/11).
- [x] **Zero outer test leakage** enforced via `protocol.contract()` assertions, inner-fold refitting of PCA/centroids/drug stats/scalers, LOO-inner-fold `drug_ooc_val_*`, and locked confirmatory split `tahoe_rep:split`.
- [x] **All 3 ICML Figures (Figures 2, 3, 4)** rendered in PDF, SVG, and 300-DPI PNG and visually inspected for zero text overlap and exact numerical fidelity.
- [x] **All 12 Section 17 scientific questions** answered candidly in `EXPERIMENT_REPORT.md` including negative and mixed results.
