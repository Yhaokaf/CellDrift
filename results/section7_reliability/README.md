# PertLift v3 — Section 7: Learning Transfer Reliability through Out-of-Context Calibration

This directory contains the complete experimental plan, statistical tables, ICML publication figures, diagnostics, and reviewer-grade research report for **PertLift v3**, which upgrades PertLift v2's fixed heuristic Manifold Gate ($\alpha_c = \exp(-25\,d_{\mathrm{scGPT}})$) into a statistically grounded, zero-leakage **Out-of-Context Conditional Reliability Calibration** framework.

---

## Directory Structure

- [`PLAN.md`](PLAN.md): Theoretical formulation, conditional risk minimization objective, empirical Bayes scope caveat, and 5-phase zero-leakage experimental protocol.
- [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md): Comprehensive ICML reviewer-grade research report containing all Phase 1–5 empirical findings (including honest negative results), statistical tests, Section 14 zero-retraining Flow diagnostics, direct answers to all **12 scientific questions (Section 17)**, and our final recommended PertLift v3 architecture.
- [`WALKTHROUGH.md`](WALKTHROUGH.md): Reproducible engineering walkthrough, exact commands, checkpoint/cache provenance, and verification summary (15/15 unit tests passing).
- `tables/`:
  - **Phase 1 (Oracle Decomposition & Feature Analysis)**:
    - `phase1_oracle_hierarchy.csv`: Global / Context / Drug / Drug-Dose / Context×Drug / PCA-Subspace Oracle ceilings across cohorts & Reference A (`Exact-Add`) vs Reference B (`Strict Shared`) + `Stage1 Shared` confound audit.
    - `phase1_cross_model_oracle_hierarchy.csv`: Architecture-agnostic cross-model Oracle decomposition across all 7 baseline models on Section 6 exports.
    - `phase1_variance_decomposition.csv`: Unweighted and correction-energy-weighted two-way variance decomposition (Context unique, Drug unique, Interaction + Residual).
    - `phase1_oracle_breakdowns.csv`: Per-organ, per-cell-line, per-drug, and per-MOA (`moa-broad`, `moa-fine`) Oracle $\alpha^*$ distributions.
    - `phase1_cross_plate_consistency_pairs.csv`: Plate 6 ↔ Plate 14 biological replicate consistency pairs (context & drug levels).
    - `phase1_feature_predictive_analysis.csv`: 5-scope predictive analysis across all cellular (scGPT, Expression PCA, Distributional), drug, and prediction-dependent features, explicitly contrasting OOD detection AUROC vs reliability estimation correlation.
  - **Phase 2–5 (Zero-Leakage Nested OOC Evaluation & Statistics)**:
    - `summary_grand_mean_std.csv`: Multi-seed (1327, 42, 2025) Mean ± Std summary across all 8 evaluation cohorts (`tahoe_rep`, `tahoe_rep_locked_split`, `tahoe_clean3`, `tahoe_crossplate_split_newdrug`, `tahoe_crossplate_split_dual_f2`, `sciplex3`, `neurips`, `gbm`), 2 gating versions (`output_space`, `internal`), 2 references (`refB`, `refA`), 4 losses, and 3 gene panels.
    - `summary_per_seed.csv`, `summary_per_split.csv`, `all_runs_summary_raw.csv`: Full per-seed and per-fold disaggregations (never treating seeds or plate replicates as independent biological replicates).
    - `all_permutations_raw.csv`: 4-type permutation test p-values (Global, Within-Seen, Within-Unseen, Within-Drug).
    - `breakdown_per_organ.csv`, `breakdown_per_cell_line.csv`, `breakdown_per_drug.csv`: Paired fine-grained performance tables.
    - `calibration_curves.csv`: Binned Predicted $\hat{\alpha}$ vs Observed Pooled Oracle $\alpha^*$ calibration tables.
    - `section14_flow_diagnostics_tahoe_rep_split2_s1327.csv` & `section14_flow_diagnostics_tahoe_clean3_split_s1327.csv`: Section 14 zero-retraining Flow post-processing (Original Flow, Residual Centering, Exact-Mean Recalibration, Nonnegative Simplex Projection) and cell- vs population-level single-cell distribution diagnostics.
- `figures/`:
  - `figure2_reliability_variation.{pdf,svg,png}` — **Figure 2: Where Does Transfer Reliability Vary?**
  - `figure3_learning_reliability.{pdf,svg,png}` — **Figure 3: Learning Transfer Reliability via Out-of-Context Calibration**
  - `figure4_adaptive_shrinkage.{pdf,svg,png}` — **Figure 4: Adaptive Reliability Shrinkage under Cross-Organ Context Shift**
- `diagnostics/`:
  - `phase1_diagnostics.json`: Structured Phase 1 diagnostics including `Stage1Sh` vs `StrictSh` drug-encoding audit and cross-plate consistency statistics.

---

## Core Code Modules

- `celldrift/reliability.py`: Exact risk geometry, multi-granularity & subspace Oracles, two-way variance decomposition, `encode_strict_components`, Version I `output_space_shrinkage`, Version II `predict_internal_gated` with all 4 Section 14 Flow post-processing modes, and leak-free `ReliabilityFeatureExtractor`.
- `celldrift/calibration.py`: `CalibrationScaler`, 4 Section 8 risk/regression calibration losses + Version II spline risk, monotone-distance gate hierarchy (`A1`–`A6`), L-BFGS+Adam solver, and inner-fold CV regularization selector.
- `tests/test_reliability.py`: 11 unit tests verifying all Section 15 invariants (paired with 4 existing tests in `tests/test_celldrift.py`; 15/15 PASS).
- `scripts/fairness_audit/`:
  - `extract_reliability_features.py`
  - `analyze_reliability_oracle.py`
  - `build_ooc_calibration_data.py`
  - `train_reliability_calibrator.py`
  - `evaluate_reliability_gate.py`
  - `run_section7_eval_sweep.py`
  - `run_section14_flow_diagnostics.py`
  - `train_locked_split.py`
  - `analyze_reliability_statistics.py`
  - `plot_reliability_figures.py`
