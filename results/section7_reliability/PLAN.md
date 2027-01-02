# PertLift v3 — Research Plan & Experimental Protocol
## Learning Transfer Reliability through Out-of-Context Calibration

---

## 1. Scientific Problem & Theoretical Foundation

In cross-organ single-cell drug perturbation prediction, learned models consistently outperform additive baselines on seen organs yet suffer severe performance reversal on unseen organs. Section 6 established the **Correction Magnitude–Reliability Mismatch** mechanism: for any reference response $\Delta_{\mathrm{ref}}$ (Reference A: `Exact-Add` for architecture-agnostic cross-model analysis; Reference B: `Strict Shared` holding full drug encoding fixed while disabling cell-dependent correction), let
$$r = \Delta_{\mathrm{true}} - \Delta_{\mathrm{ref}}, \qquad \hat{r} = \Delta_{\mathrm{model}} - \Delta_{\mathrm{ref}}.$$
Under linear output-space shrinkage $\Delta_{\mathrm{cal}}(\alpha) = \Delta_{\mathrm{ref}} + \alpha \hat{r}$ with $\alpha \in [0, 1]$, the exact quadratic prediction risk identity holds:
$$\|\Delta_{\mathrm{true}} - \Delta_{\mathrm{cal}}(\alpha)\|^2 = \|r\|^2 - 2\alpha\langle \hat{r}, r\rangle + \alpha^2\|\hat{r}\|^2.$$
With correction alignment $A = \cos(\hat{r}, r)$ and relative magnitude $M = \|\hat{r}\|/\|r\|$, normalized excess error over $\Delta_{\mathrm{ref}}$ is $M(M - 2A)$; negative transfer occurs whenever $\alpha M > 2A$.

### Conditional Risk Minimization Objective
Given strictly inference-time observable reliability features $z$ (derived without treated cells from the target context), the Bayes-optimal conditional shrinkage function minimizing conditional squared risk is
$$\alpha^*(z) = \arg\min_{\alpha \in [0,1]} \mathbb{E}\big[\|r - \alpha \hat{r}\|^2 \mid z\big] = \operatorname{clip}\!\left(\frac{\mathbb{E}[\langle \hat{r}, r\rangle \mid z]}{\mathbb{E}[\|\hat{r}\|^2 \mid z]},\, 0,\, 1\right).$$

**Statistical Scope & Empirical Bayes Caveat.** We do *not* claim this estimator is automatically James–Stein or Empirical Bayes optimal without additional assumptions. An Empirical Bayes interpretation holds strictly under a hierarchical Gaussian model where $r \mid \hat{r}, z \sim \mathcal{N}(\rho(z)\hat{r}, \sigma^2(z) I)$ (or isotropic Gaussian prior/error with signal-to-noise ratio $\mathrm{SNR}(z)$ yielding posterior contraction $\frac{\mathrm{SNR}(z)}{1+\mathrm{SNR}(z)}$). Because perturbation responses exhibit gene–gene covariance and non-Gaussian heavy tails, we adopt **Conditional Risk Minimization** directly as our primary theoretical foundation, treating Empirical Bayes shrinkage strictly as an illuminating special case.

---

## 2. Five-Phase Execution Plan

### Phase 1 — Oracle Reliability Decomposition & Reliability Feature Analysis
1. **Multi-Granularity Oracle Ceiling** (`scripts/fairness_audit/analyze_reliability_oracle.py`):
   - Granularities: `Global` ($\alpha_{\text{global}}$), `Context` ($\alpha_c$), `Drug` ($\alpha_d$), `Drug-Dose` ($\alpha_{d,\text{dose}}$), `Context×Drug` ($\alpha_{c,d}$), and exploratory `PCA Subspace` (rank-16/32) on both Reference A (`Exact-Add`) and Reference B (`Strict Shared`).
   - Audit of `stage1_shared_only=True` vs `Strict Shared` (`struct_only=False` with cell-dependent branches disabled) to eliminate drug-encoding confounds.
   - Two-way variance decomposition (unweighted and correction-energy-weighted) quantifying unique Context, unique Drug, and Context×Drug Interaction + Residual variance shares.
   - Cross-plate biological replicate consistency (Tahoe Plate 6 vs Plate 14) and MOA stratification (`drug_metadata.parquet`).
2. **Inference-Time Feature Predictiveness** (`scripts/fairness_audit/extract_reliability_features.py`):
   - *Cellular context*: scGPT cell-level mean/median, centroid, kNN-3/5, local density; control expression pseudobulk cosine, train-only PCA-50/128 cosine/L2/standardized-L2/kNN-3, regularized Mahalanobis; distributional MMD, Wasserstein-2, and covariance Frobenius distance.
   - *Drug*: Morgan/ECFP4 Tanimoto distance, RDKit distance, `log_dose`, training cross-context response variance/consistency/direction consistency/magnitude (with Tanimoto-kNN fallback for unseen drugs), plus leave-one-inner-fold-out drug OOC validation reliability (`drug_ooc_val_alpha`, `drug_ooc_val_excess_mse`).
   - *Prediction-dependent*: $\|\hat{r}\|$, $\|\Delta_{\mathrm{shared}}\|$, $\|\Delta_{\mathrm{ungated}}\|$, relative magnitude proxy, $\cos(\Delta_{\mathrm{shared}}, \hat{r})$, and 3-seed ensemble disagreement.
   - Evaluated across 5 scopes (All, Within-Seen, Within-Unseen, Within-Drug across contexts, Within-Context across drugs), explicitly separating **OOD identification AUROC** from **reliability estimation correlation**.

### Phase 2 — Modular Calibration Library, Gate Hierarchy & Two Gating Locations
- Library modules: `celldrift/reliability.py`, `celldrift/calibration.py`, covered by 11 automated unit tests in `tests/test_reliability.py` (+ 4 original `tests/test_celldrift.py` tests).
- **Gate Hierarchy (A0–A6)**:
  - `A0`: Original `exp(-25 * d_scGPT)` and `exp(-tau * d_expr)`
  - `A1`: Learned global shrinkage $\sigma(b)$
  - `A2`: Single-distance monotone gate $\sigma(b - w_1 D)$ ($w_1 \ge 0$) across scGPT cell/centroid, Expr PCA-128, and Mahalanobis
  - `A3`: Dual-distance monotone gate $\sigma(b - w_1 D_{\mathrm{scGPT}} - w_2 D_{\mathrm{expr}})$ ($w_1, w_2 \ge 0$)
  - `A4`: Drug- & prediction-aware gates (`A4_drug_struct_only`, `A4_drug_ooc`, `A4_pred_only`, `A4_drug_aware`)
  - `A5`: Factorized reliability gate $\alpha_{\mathrm{base}}(d) \cdot \exp(-\lambda_1(d) D_{\mathrm{scGPT}} - \lambda_2(d) D_{\mathrm{expr}})$ ($\lambda_1, \lambda_2 \ge 0$)
  - `A6`: Lightweight monotone-distance residual MLP
- **Two Gating Locations**:
  - *Version I (Output-Space Reliability Shrinkage)*: $q_{\mathrm{cal}} = q_{\mathrm{shared}} + \alpha_{c,d}(q_{\mathrm{full}} - q_{\mathrm{shared}})$, strictly matching Section 3 risk identity and preserving non-negativity before Exact-Mean Analytical Lifting.
  - *Version II (Internal Reliability Gating)*: replaces fixed $\alpha$ inside FiLM / cell-specific / cell-baseline heads, optimized directly via 21-node exact FiLM risk interpolation without assuming output-space linearity.
- **Four Calibration Loss Ablations**: Direct prediction risk (`direct_risk`, primary), Oracle $\alpha$ regression (`oracle_regression`), Correction-energy-weighted regression (`energy_weighted_regression`), and Normalized excess-risk minimization (`normalized_excess_risk`), evaluated on 3 gene panels (`de50`, `top500`, `all` — strictly from inner calibration labels).

### Phase 3 — Strict Zero-Leakage Nested Leave-One-Context-Out (LOCO) Calibration
- Implemented in `scripts/fairness_audit/build_ooc_calibration_data.py`.
- For each outer split, strictly partitions outer-train contexts into $K$ disjoint inner folds (plus inner drug holdouts on `tahoe_crossplate`, and stratified held-out pairs in inner-seen contexts to span both near- and far-manifold regimes).
- Every inner fold independently refits PCA, centroids, regularized Mahalanobis covariance, training drug statistics, and an independent inner `CellDriftModel` strictly on `inner_train`.
- Inner-fold cross-validation selects $L_2$ regularization (`1e-3` to `5.0`) and equal-budget validation constants (`val_tuned_best_const`, `val_tuned_expr_tau`) without ever inspecting outer test labels or outer test DEG indices.

### Phase 4 — Multi-Fold, Multi-Seed, Unseen-Drug & Cross-Dataset Validation
1. **Priority 1**: `tahoe_rep:split2` (P6→P14; 39 seen + 9 unseen lines; 3 seeds `1327, 42, 2025` with seed-matched nested OOC) + untouched locked confirmatory split `tahoe_rep:split`.
2. **Priority 2**: `tahoe_clean3` 5-fold Leave-Organ-Out (9 organs, 11,758 OOD groups, 3 seeds).
3. **Priority 3**: `tahoe_crossplate` (`split_newdrug` unseen drugs; `split_dual_f2` dual unseen organ × unseen drug; 3 seeds).
4. **Priority 4**: Cross-dataset transfer (`sciplex3` 3 folds, `neurips` 3 folds, `gbm` 4 folds with explicit small-sample caveats).
5. **Section 14 Zero-Retraining Flow Diagnostics**: Anchor-Only (cell- vs pop-level, orig vs calibrated) vs Original Flow, Flow + Residual Centering, Flow + Exact-Mean Recalibration, and Flow + Nonnegative Simplex Projection on DE50 MSE, All-Gene MSE, Energy Distance, Sinkhorn, SC std ratio, Covariance Frobenius error, and exact mean drift.

### Phase 5 — Rigorous Statistics, ICML Figures 2–4 & Reviewer-Grade Synthesis
- Paired evaluation on identical checkpoints across 18+ controls (including Shuffled and Inverted negative controls); cluster-bootstrap 95% CIs (by cell line and by drug); 4-type permutation tests (Global, Within-Seen, Within-Unseen, Within-Drug); reliability calibration curves; per-fold, per-seed, per-organ, per-line, and per-drug tables; ICML Figures 2–4 (PDF/SVG/PNG); and a critical report answering all 12 questions in Section 17.
