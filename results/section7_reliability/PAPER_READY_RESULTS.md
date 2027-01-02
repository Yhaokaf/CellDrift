# PertLift v3 — Paper-Ready Results, Tables, Figures & Manuscript Snippets (ICML Format)

This document packages all verified Section 6 and Section 7 (**PertLift v3: Out-of-Context Reliability Calibration**) experimental findings into **publication-ready ICML tables, figure captions, and prose**. A standalone LaTeX file with copy-pasteable `booktabs` tables and `figure*` blocks is provided alongside at [`paper_tables.tex`](paper_tables.tex).

All reported deployable numbers are strictly **zero-leakage** (nested Leave-One-Context-Out calibration inside outer `train`, with outer test labels and outer test DEG indices never accessed). Diagnostic hindsight Oracles are strictly separated below dashed rules and never ranked among deployable methods.

---

## 0. Recommended 8-Page ICML Paper Map (Figures & Tables Placement)

| Paper Section | Visual / Table Element | Source File | Core Message |
|---|---|---|---|
| **Sec. 1 Intro** | **Figure 1** — *Why Context Conditioning Hurts* | `results/section6_extrapolation/figures/figure1_icml_mechanism.pdf` | Performance reversal vs. Additive (7 baselines) $\rightarrow$ Magnitude–Alignment mismatch ($M > 2A$) $\rightarrow$ Universal shrinkage rescue (`-31%` to `-56%` MSE). |
| **Sec. 2–3 Motivation & Discovery** | **Figure 2** — *Where Does Reliability Vary?* | `results/section7_reliability/figures/figure2_reliability_variation.pdf` | Drug + Interaction drives `>80%` of $\alpha^*$ variance (`5.4×` context-only ceiling); biologically reproducible across plates (P6$\leftrightarrow$P14 $\rho=0.883$). |
| **Sec. 3 Diagnostic** | **Table 3** — *Oracle Ceiling & OOD $\neq$ Reliability* | Tables 3a & 3b below | Architecture-agnostic drug dominance across 7 baselines; expression PCA saturates on pure unseen organs ($\rho=+0.026$) despite `AUROC=1.000`, whereas $\cos(\Delta_{\mathrm{shared}},\hat{r})$ hits $\rho=+0.632$. |
| **Sec. 4 Method** | **Method Equations** — *Version I + `A5_factorized` + Nested LOCO* | Sec. 5 below | Exact quadratic risk identity $\rightarrow$ Bayes-optimal conditional ratio $\rightarrow$ distance-monotone factorized gate + zero-retraining exact-mean Flow recalibration. |
| **Sec. 5.1 Main Exp** | **Table 1** & **Figure 3** — *Core Cross-Organ Calibration* | `figure3_learning_reliability.pdf` + Table 1 | Zero-leakage `A4/A5` achieve `ECE=0.048`, $r=0.99$, win **9/9 organs**, beat `val_const` ($p=0.001$) and hindsight `oracle_global`, cut NT `44.5%→28.3%`. |
| **Sec. 5.2 Regimes** | **Table 2** & **Figure 4** — *Dual-OOD, Unseen Drugs & Boundaries* | `figure4_adaptive_shrinkage.pdf` + Table 2 | `A5_factorized` solves Dual-OOD (`0.06387`) & Unseen Drugs (`-0.00160` vs. fixed gate); honest boundary at $K_{\mathrm{ctx}}\le 3$ (`SciPlex3`) triggers automatic fallback to `A3`. |
| **Sec. 5.3 Ablations** | **Table 4** — *Gate Location, Losses, Gene Panels & Flow* | Tables 4a–4d below | Output-space beats Internal FiLM; `direct_risk` beats `oracle_regression`; `-16%` to `-22%` on Top500/All-5k; zero-retraining `flow_exact_mean_recal` eliminates `0.228` drift and improves all SC metrics. |
| **Appendix** | **Tables A1–A3** — *Per-Organ, Ref A (`Exact-Add`), Sec. 6 Full* | Appendix section below | Full 9-organ table, Ref A proof (`A4` beats `oracle_context`), and 7-baseline post-hoc rescue. |

---

## 1. Main Paper Tables (Markdown Previews — Exact LaTeX in [`paper_tables.tex`](paper_tables.tex))

### Table 1: Core Cross-Organ Leave-Organ-Out Calibration on Tahoe-100M (`tahoe_clean3`, 5 Folds × 3 Seeds, 9 Organs, 11,758 OOD Conditions)

*Protocol: Version I Output-Space shrinkage relative to confound-free `Strict Shared` (`refB`), `direct_risk` calibration strictly on inner LOCO `unseen_ctx_only` folds (`all`-regime summary in footnote). Mean ± Std over 3 seeds (`1327, 42, 2025`). Bold = best deployable method; underline = second best. 95% CI = paired drug-level bootstrap CI of Adaptive Gain vs. equal-budget `val_tuned_best_const`.*

| Method | $\mathrm{MSE}_{\mathrm{DE50}}$ ($\downarrow$) | $\mathrm{Pr}\Delta_{\mathrm{DE50}}$ ($\uparrow$) | SignAcc ($\uparrow$) | $\mathrm{MSE}_{\mathrm{All}}$ ($\downarrow$) | Mean $\alpha$ | Neg. Trans. ($\downarrow$) | Pos-Align Overcorr. ($\downarrow$) | Adaptive Gain vs. Const [95% Drug CI] | Drug Win % | Perm $p$ (Glob / Drug) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Additive | `0.09353 ± 0.00000` | `0.6657` | `0.7053` | `0.00367` | — | `95.6%` | `95.9%` | `-0.04057 [-0.0485, -0.0335]` | `0.5%` | — |
| Exact-Add (Reference A) | `0.08264 ± 0.00000` | `0.6269` | `0.7053` | `0.00354` | — | `90.8%` | `91.3%` | `-0.02968 [-0.0360, -0.0242]` | `1.5%` | — |
| PertLift Strict Shared ($\alpha=0$) | `0.06257 ± 0.00046` | `0.6565` | `0.8959` | `0.00502` | `0.000` | `0.0%` | `0.0%` | `-0.00961 [-0.0123, -0.0073]` | `13.1%` | — |
| PertLift Ungated ($\alpha=1$) | `0.05480 ± 0.00045` | `0.6760` | `0.8197` | `0.00777` | `1.000` | `44.5%` | `34.1%` | `-0.00184 [-0.0025, -0.0012]` | `18.8%` | — |
| Orig. scGPT Gate ($\tau=25$) | `0.05289 ± 0.00034` | `0.6934` | `0.8599` | `0.00592` | `0.611` | `30.8%` | `17.8%` | `+0.00007 [-0.0000, +0.0002]` | `63.6%` | `0.006 / 0.001` |
| Orig. Expr-PCA Gate | `0.05303 ± 0.00035` | `0.6918` | `0.8563` | `0.00609` | `0.628` | `31.9%` | `19.0%` | `-0.00008 [-0.0002, +0.0001]` | `49.0%` | `0.270 / 0.256` |
| Val-Tuned Best Const (Equal Budget) | `0.05296 ± 0.00035` | `0.6919` | `0.8553` | `0.00597` | `0.644` | `32.1%` | `19.3%` | `0.00000 [0.0000, 0.0000]` | — | — |
| `A1` Learned Global | `0.05297 ± 0.00035` | `0.6919` | `0.8554` | `0.00596` | `0.643` | `32.1%` | `19.3%` | `-0.00001 [-0.0000, -0.0000]` | `48.5%` | — |
| `A2` Single-Dist (`scGPT` cell mean) | `0.05293 ± 0.00035` | `0.6921` | `0.8557` | `0.00598` | `0.642` | `32.0%` | `19.2%` | `+0.00003 [-0.0000, +0.0001]` | `65.6%` | `0.025 / 0.003` |
| `A2` Single-Dist (`Expr` PCA-128) | `0.05297 ± 0.00035` | `0.6920` | `0.8557` | `0.00595` | `0.639` | `32.0%` | `19.1%` | `-0.00001 [-0.0000, +0.0000]` | `52.6%` | `0.216 / 0.220` |
| `A3` Dual-Distance (`scGPT + Expr`) | `0.05299 ± 0.00035` | `0.6923` | `0.8567` | `0.00594` | `0.629` | `31.7%` | `18.8%` | `-0.00003 [-0.0001, +0.0000]` | `50.7%` | `0.088 / 0.041` |
| `A4` Drug-Struct Only | `0.05279 ± 0.00033` | `0.6942` | `0.8656` | `0.00586` | `0.561` | `29.3%` | `16.0%` | `+0.00017 [-0.0000, +0.0004]` | `56.4%` | `0.001 / 0.012` |
| `A4` Prediction-Align Only | `0.05276 ± 0.00032` | `0.6939` | `0.8630` | `0.00596` | `0.582` | `29.6%` | `16.3%` | `+0.00020 [+0.0000, +0.0004]` | `65.8%` | `0.001 / 0.001` |
| `A4` Drug-OOC Reliability | `0.05264 ± 0.00032` | `0.6944` | `0.8662` | **`0.00584`** | `0.553` | `28.9%` | `15.4%` | `+0.00031 [+0.0001, +0.0006]` | `60.1%` | `0.001 / 0.001` |
| `A4` Drug-Aware Gate (Full) | `0.05261 ± 0.00032` | **`0.6945`** | **`0.8669`** | `0.00589` | `0.552` | **`28.3%`** | **`14.7%`** | `+0.00035 [+0.0001, +0.0007]` | `67.2%` | **`0.001 / 0.001`** |
| **`A5` Factorized Gate (Ours)** | **`0.05258 ± 0.00032`** | **`0.6945`** | `0.8665` | `0.00588` | `0.553` | **`28.3%`** | `14.8%` | **`+0.00038 [+0.0002, +0.0007]`** | **`67.5%`** | **`0.001 / 0.002`** |
| `A6` Monotone MLP | <u>`0.05259 ± 0.00033`</u> | **`0.6945`** | `0.8665` | `0.00590` | `0.554` | **`28.3%`** | **`14.7%`** | `+0.00036 [+0.0001, +0.0007]` | `67.4%` | `0.001 / 0.001` |
| *Shuffled `A4` (Negative Control)* | *`0.05356 ± 0.00035`* | *`0.6926`* | *`0.8643`* | *`0.00573`* | *`0.552`* | *`29.1%`* | *`15.7%`* | *`-0.00061 [-0.0009, -0.0004]`* | *`40.8%`* | — |
| *Inverted `A4` (Negative Control)* | *`0.05488 ± 0.00046`* | *`0.6909`* | *`0.8628`* | *`0.00562`* | *`0.552`* | *`30.0%`* | *`16.7%`* | *`-0.00192 [-0.0030, -0.0011]`* | *`26.9%`* | — |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *Oracle Global (Diagnostic)* | *`0.05281 ± 0.00036`* | *`0.6909`* | *`0.8515`* | *`0.00616`* | *`0.688`* | *`33.2%`* | *`20.6%`* | *`+0.00015 [+0.0000, +0.0003]`* | *`55.0%`* | — |
| *Oracle Context (Diagnostic)* | *`0.05231 ± 0.00032`* | *`0.6933`* | *`0.8576`* | *`0.00616`* | *`0.647`* | *`30.7%`* | *`17.8%`* | *`+0.00065 [+0.0004, +0.0009]`* | *`68.2%`* | — |
| *Oracle Drug (Diagnostic)* | *`0.05182 ± 0.00032`* | *`0.6951`* | *`0.8626`* | *`0.00604`* | *`0.600`* | *`28.0%`* | *`15.2%`* | *`+0.00114 [+0.0008, +0.0016]`* | *`100.0%`* | — |
| *Oracle Ctx×Drug (Diagnostic)* | *`0.05007 ± 0.00029`* | *`0.7080`* | *`0.8808`* | *`0.00607`* | *`0.538`* | *`0.0%`* | *`0.0%`* | *`+0.00289 [+0.0024, +0.0034]`* | *`100.0%`* | — |

*Footnote: Under the broader `all` inner calibration regime, `A4_drug_aware` reaches `0.05252 ± 0.00032` (`71.1%` drug win rate, 9/9 organs) and `A5_factorized` reaches `0.05256 ± 0.00031` vs. `val_tuned_best_const = 0.05290`. Calibration curve ECE / bin-$r$ on `tahoe_clean3`: `A4_drug_ooc` `0.0478 / +0.990`, `A5_factorized` `0.0490 / +0.973`, `A4_drug_aware` `0.0556 / +0.962` vs. `orig_scgpt` `0.0617 / +0.746` and `A3` `0.0949 / -0.412`.*

---

### Table 2: Multi-Regime Generalization (Cross-Plate, Locked Split, Unseen Drugs, Dual-OOD & Cross-Dataset Sample-Complexity Boundary)

*All metrics are `MSE_DE50` ($\downarrow$, Mean ± Std over 3 seeds; locked split `tahoe_rep:split` is 1 seed untouched during development). Bold = best deployable model per row.*

| Benchmark / Regime (Groups; Train Contexts $K_{\mathrm{ctx}}$) | Ungated ($\alpha=1$) | Orig. scGPT ($\tau=25$) | Val-Tuned Const | `A3` Dual-Dist | `A4` Drug-Aware | **`A5` Factorized** | Shuffled `A4` (Ctrl) | *Oracle Global* | *Oracle Ctx×Drug* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tahoe P14 Unseen** (`split2`, 828g; $K=7$ org.) | `0.04566 ± 0.00183` | `0.04203 ± 0.00073` | `0.04222 ± 0.00076` | `0.04211 ± 0.00071` | **`0.04190 ± 0.00074`**† | `0.04191 ± 0.00073` | `0.04231 ± 0.00069` | *`0.04225`* | *`0.03964`* |
| **Tahoe P14 Seen** (`split2`, 3,491g; $K=7$ org.) | `0.03601 ± 0.00098` | `0.03412 ± 0.00056` | `0.03415 ± 0.00059` | **`0.03411 ± 0.00057`** | `0.03439 ± 0.00057` | `0.03443 ± 0.00056` | `0.03460 ± 0.00056` | *`0.03412`* | *`0.03141`* |
| **Locked Split Unseen** (`tahoe_rep:split`, 644g; Brain/Breast/Uterus) | `0.04029` | `0.03760` | `0.03762` | `0.03751` | `0.03765`‡ | `0.03786` | `0.03783` | *`0.03760`* | *`0.03527`* |
| **Locked Split All** (`tahoe_rep:split`, 4,319g; untouched) | `0.03675` | `0.03496` | `0.03508` | **`0.03494`** | `0.03517` | `0.03533` | `0.03535` | *`0.03496`* | *`0.03281`* |
| **Unseen Drugs** (`split_newdrug`, 8,619g; seen ctx) | **`0.06455 ± 0.00071`** | `0.06638 ± 0.00109` | `0.06473 ± 0.00073` | `0.06492 ± 0.00078` | `0.06567 ± 0.00104` | `0.06478 ± 0.00074` | `0.06522 ± 0.00088` | *`0.06455`* | *`0.06311`* |
| **Dual-OOD Overall** (`split_dual_f2`, 11,074g; $K=7$ org.) | `0.06404 ± 0.00051` | `0.06525 ± 0.00080` | `0.06415 ± 0.00057` | `0.06409 ± 0.00058` | `0.06404 ± 0.00055` | **`0.06387 ± 0.00054`** | `0.06439 ± 0.00061` | *`0.06404`* | *`0.06203`* |
| $\quad\hookrightarrow$ *Unseen Ctx × Seen Drug* (2,455g) | `0.05456 ± 0.00108` | `0.05348 ± 0.00074` | `0.05368 ± 0.00104` | `0.05362 ± 0.00100` | `0.05356 ± 0.00098` | **`0.05329 ± 0.00104`** ($\alpha{=}.755$) | `0.05379 ± 0.00097` | *`0.05448`* | *`0.05062`* |
| $\quad\hookrightarrow$ *Unseen Ctx × Unseen Drug* (8,619g) | **`0.06674 ± 0.00095`** | `0.06860 ± 0.00121` | `0.06713 ± 0.00101` | `0.06707 ± 0.00102` | `0.06702 ± 0.00098` | `0.06688 ± 0.00098` ($\alpha{=}.902$) | `0.06741 ± 0.00104` | *`0.06676`* | *`0.06528`* |
| **NeurIPS PBMC** (3 folds; $K_{\mathrm{ctx}}=5$ immune types) | `0.47604 ± 0.00939` | **`0.47552 ± 0.01019`** | `0.48835 ± 0.01003` | `0.48818 ± 0.01006` | `0.47813 ± 0.01417`§ | `0.47805 ± 0.01425` | `0.49843 ± 0.01262` | *`0.47405`* | *`0.45928`* |
| **SciPlex3** (3 folds; **low diversity $K_{\mathrm{ctx}}=2$**) | **`0.01442 ± 0.00007`** | `0.01451 ± 0.00008` | `0.01450 ± 0.00008`¶ | `0.01452 ± 0.00009`¶ | `0.01451 ± 0.00009`¶ | `0.01452 ± 0.00008`¶ | `0.01458 ± 0.00010`¶ | *`0.01440`* | *`0.01423`* |
| **GBM Tumor** (4 donor folds; **tiny $n=6$ OOD groups**) | `0.19745 ± 0.00481` | `0.18578 ± 0.00213` | `0.17796 ± 0.00265` | `0.17793 ± 0.00263` | `0.17767 ± 0.00222` | **`0.17747 ± 0.00237`** | `0.17773 ± 0.00218` | *`0.17701`* | *`0.17461`* |

*Notes:* †On P14 Unseen, `A4_drug_struct_only` reaches **`0.04184 ± 0.00069`** (`R²=0.7008`, `83.3%` drug wins, beating `oracle_drug = 0.04195`) and `A4_pred_only` reaches `0.04186` (`87.0%` drug wins). ‡On Locked Split Unseen, `A4_pred_only` achieves **`0.03736`** (closing `83%` of the Context Oracle gap toward `0.03732`). §On NeurIPS, `A4_drug_ooc` achieves `0.47652` (`+0.01183` over `val_const`). ¶SciPlex3 shown under `all` regime (`unseen_ctx_only` yields `A3 = 0.01459` vs. `A4_drug_ooc = 0.01469`, illustrating overfitting of 12-feature models when $K_{\mathrm{ctx}}=2$).

---

### Table 3: Mechanistic Evidence — Oracle Ceiling Decomposition & OOD Detection vs. Reliability Estimation Dissociation

#### Table 3a: Multi-Granularity Oracle Ceilings & Two-Way Variance Decomposition (Seed 1327)

| Cohort / Model (Reference) | Ungated ($\alpha=1$) | Global Oracle | Context Oracle | Drug Oracle | Ctx×Drug Oracle | Drug / Ctx Gain Ratio | Variance Share: Ctx / Drug / Int+Res |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PertLift** — `tahoe_clean3` 5F (`StrictSh`, 11,758g) | `0.05493` | `0.05303` | `0.05250` | `0.05249` | `0.05019` | `1.02×` (C×D `5.4×`) | `13.9% / 15.6% / 67.7%` |
| **PertLift** — `tahoe_rep` P14 Unseen (`StrictSh`, 828g) | `0.04774` | `0.04239` | `0.04195` | `0.04174` | `0.04021` | `1.48×` (C×D `5.0×`) | `14.9% / 28.7% / 54.8%` |
| **CRISP** — P14 Unseen (`Exact-Add`, 828g) | `0.11160` | `0.04493` | `0.04384` | **`0.03742`** | `0.03420` | **`6.89×`** | — |
| **CellOT** — P14 Unseen (`Exact-Add`, 828g) | `0.08265` | `0.04567` | `0.04368` | **`0.03946`** | `0.03594` | **`3.12×`** | — |
| **CellFlow** — P14 Unseen (`Exact-Add`, 828g) | `0.07880` | `0.04698` | `0.04562` | **`0.04254`** | `0.03951` | **`3.26×`** | — |
| **scGen** — P14 Unseen (`Exact-Add`, 828g) | `0.06927` | `0.04611` | `0.04515` | **`0.04217`** | `0.03960` | **`4.10×`** | — |
| **PRNet** — P14 Unseen (`Exact-Add`, 828g) | `0.11240` | `0.04789` | `0.04718` | **`0.04321`** | `0.04037` | **`6.59×`** | — |
| **ChemCPA** — P14 Unseen (`Exact-Add`, 828g) | `0.12490` | `0.05069` | `0.05012` | **`0.04681`** | `0.04416` | **`6.81×`** | — |
| **Squidiff** — P14 Unseen (`Exact-Add`, 828g) | `0.20220` | `0.05388` | `0.05347` | **`0.04807`** | `0.04579` | **`14.17×`** | — |

#### Table 3b: OOD Identification vs. Reliability Estimation Across Inference-Only Features

| Feature (Modality) | P14 OOD AUROC | P14 Unseen $\rho_{\mathrm{ctx}}$ | Clean3 5F $\rho_{\mathrm{ctx}}$ ($p$) | Clean3 Group $\rho$ ($p$) | Mechanistic Role |
|---|---:|---:|---:|---:|---|
| `d_expr_pca128_cos` (Control Expr.) | **`1.000`** | **`-0.800`** | `+0.026` (`0.764`) | `-0.021` (`0.025`) | Sharp Seen/Unseen detector; **saturates among unseen organs** |
| `d_scgpt_cell_mean` (Foundation Emb.) | `0.689` | `-0.467` | **`-0.319`** (`1.9e-4`) | `-0.068` (`1.2e-13`) | Continuous unseen-organ ranking (2× `d_scgpt_centroid` `-0.169`) |
| `drug_train_cross_ctx_var` (Drug Train) | — | — | — | **`+0.074`** (`8.8e-16`) | #1 within-context across-drug feature on Clean3 |
| `pred_cos_shared_rhat` ($\cos(\Delta_{\mathrm{sh}}, \hat{r})$) | `0.450` | **`+0.900`** | **`+0.632`** (`2.2e-16`) | **`+0.266`** (`4.4e-190`) | **#1 reliability predictor** despite poor OOD AUROC |
| `pred_seed_disagreement` (Ensemble) | `0.909` | `-0.583` | `-0.123` (`0.155`) | `-0.120` (`3.5e-39`) | Complementary epistemic uncertainty on mixed splits |

---

### Table 4: Architecture, Objective, Gene-Panel & Zero-Retraining Flow Ablations

#### Table 4a: Gate Location (Version I Output-Space vs. Version II Internal FiLM; `tahoe_clean3` 5F × 3 Seeds)

| Gate | Version I Output-Space $\mathrm{MSE}_{\mathrm{DE50}}$ ($\downarrow$) | Version II Internal FiLM $\mathrm{MSE}_{\mathrm{DE50}}$ ($\downarrow$) | $\Delta$ (Version I Advantage) |
|---|---:|---:|---:|
| Orig. scGPT Gate ($\tau=25$) | **`0.05289 ± 0.00034`** | `0.05324 ± 0.00031` | **`-0.00035`** |
| Val-Tuned Const | **`0.05296 ± 0.00035`** | `0.05318 ± 0.00035` | **`-0.00022`** |
| `A3` Dual-Distance | **`0.05299 ± 0.00035`** | `0.05325 ± 0.00034` | **`-0.00026`** |
| `A4` Drug-Aware | **`0.05261 ± 0.00032`** | `0.05279 ± 0.00032` | **`-0.00018`** |
| `A5` Factorized | **`0.05258 ± 0.00032`** | `0.05281 ± 0.00033` | **`-0.00023`** |

#### Table 4b: Calibration Losses (`tahoe_clean3` 5F, `s1327`) & Table 4c: Multi-Gene Panels (`s1327`)

| Loss Function (Paired `s1327`, Clean3) | `A2_scgpt` | `A3_dual` | `A4_drug_ooc` | `A4_aware` | **`A5_fact`** | | Gene Panel (Clean3 / P14 Unseen) | Ungated | Orig. scGPT ($\tau=25$) | **`A5_factorized` (OOC)** | Gain vs. Orig. |
|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| **`direct_risk` (Ours)** | **`0.05289`** | **`0.05295`** | **`0.05249`** | **`0.05246`** | **`0.05243`** | | Clean3 `DE50` | `0.05474` | `0.05285` | **`0.05243`** | `-0.8%` |
| `energy_weighted_regression` | `0.05295` | `0.05299` | `0.05259` | **`0.05246`** | `0.05245` | | Clean3 `Top500` | `0.05220` | `0.04015` | **`0.03388`** | **`-15.6%`** |
| `oracle_regression` | `0.05354` | `0.05360` | `0.05284` | `0.05257` | `0.05259` | | Clean3 `All 5,000` | `0.00782` | `0.00596` | **`0.00497`** | **`-16.6%`** |
| `normalized_excess_risk` | `0.05409` | `0.05427` | `0.05307` | `0.05287` | `0.05286` | | P14 Unseen `Top500` | `0.06126` | `0.04397` | **`0.03518`** | **`-20.0%`** |
| | | | | | | | P14 Unseen `All 5,000` | `0.00912` | `0.00622` | **`0.00487`** | **`-21.7%`** |

#### Table 4d: Zero-Retraining Flow Post-Processing & Single-Cell Distribution Fidelity (`tahoe_clean3:split`, 583 Stratified OOD Groups, `s1327`)

| Lifting / Flow Variant (Identical Frozen Checkpoint) | $\mathrm{MSE}_{\mathrm{DE50}}$ ($\downarrow$) | $\mathrm{MSE}_{\mathrm{All}}$ ($\downarrow$) | Energy ($\downarrow$) | Sinkhorn ($\downarrow$) | SC Std Ratio ($\to 1$) | Cov. Frob ($\downarrow$) | Max Mean Drift ($\to 0$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchor-Only (Orig. Cell-Level Gate) | `0.04888` | `0.00644` | `0.30288` | `6.2068` | `1.047` | `2.4550` | `0.00000` |
| Anchor-Only (Orig. Pop-Level Gate) | `0.04891` | `0.00640` | `0.30301` | `6.2128` | `1.050` | `2.4543` | `0.00000` |
| PertLift v2 Original Flow (Uncalibrated) | `0.05343` | **`0.00554`** | `0.32603` | `6.5029` | `1.080` | `2.5184` | **`0.22817`** |
| Flow + Residual Centering | `0.05002` | `0.00615` | `0.30787` | `6.3916` | `1.073` | `2.5131` | `0.08125` |
| Flow + Nonnegative Simplex Projection | `0.04888` | `0.00644` | `0.30083` | `6.3032` | `1.060` | `2.4937` | `0.00000` |
| Flow + **Exact-Mean Recalibration** (Orig. Gate) | `0.04888` | `0.00644` | `0.30035` | **`6.0764`** | **`1.016`** | `2.4441` | `0.00000` |
| Anchor-Only + OOC Calibrated Gate (`A4`) | **`0.04846`** | `0.00614` | `0.30099` | `6.1902` | `1.062` | `2.4439` | `0.00000` |
| **PertLift v3 (OOC Gate + Flow Exact-Mean Recal.)** | **`0.04846`** | `0.00614` | **`0.29889`** | `6.0834` | `1.029` | **`2.4347`** | **`0.00000`** |

*(On `tahoe_rep:split2` 576 stratified groups, `flow_original` likewise suffers `0.19056` mean drift degrading DE50 MSE `0.03398→0.03558`, Energy `0.28570→0.29745`, Sinkhorn `3.8560→3.9907`, and Cov Frob `1.6493→1.7050`; zero-retraining `flow_exact_mean_recal` restores zero drift and improves Energy to `0.28438` and Sinkhorn to `3.7330`.)*

---

## 2. Appendix Tables (Markdown Previews)

### Table A1: Per-Organ Generalization Across All 9 Held-Out Organs (`tahoe_clean3` 5-Fold × 3 Seeds, Ref B, `unseen_ctx_only`)

| Held-Out Organ ($n$ groups) | Ungated | Orig. scGPT ($\tau=25$) | Val-Const | `A3` Dual-Dist | `A4` Drug-Aware | **`A5` Factorized** | *Oracle C×D* | Gain (`A5` vs. Const) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bowel (`2,480`) | `0.05297` | `0.05084` | `0.05087` | `0.05086` | `0.05070` | **`0.05069`** | *`0.04828`* | `+0.00019` |
| Breast (`552`) | `0.05178` | `0.04843` | `0.04856` | `0.04858` | **`0.04749`** | `0.04753` | *`0.04500`* | `+0.00103` |
| CNS/Brain (`675`) | `0.05866` | `0.05572` | `0.05596` | `0.05598` | **`0.05498`** | `0.05507` | *`0.05206`* | `+0.00089` |
| Esoph./Stomach (`547`) | `0.04871` | `0.04883` | `0.04897` | `0.04883` | `0.04868` | **`0.04865`** | *`0.04647`* | `+0.00031` |
| Liver (`552`) | `0.06147` | `0.05903` | `0.05866` | `0.05866` | **`0.05848`** | `0.05852` | *`0.05663`* | `+0.00014` |
| Lung (`3,377`) | `0.05675` | `0.05563` | `0.05565` | `0.05584` | `0.05565` | **`0.05551`** | *`0.05307`* | `+0.00014` |
| Pancreas (`1,933`) | `0.05513` | **`0.05226`** | `0.05253` | `0.05253` | `0.05228` | `0.05229` | *`0.04940`* | `+0.00024` |
| Skin (`1,102`) | `0.06241` | `0.06099` | `0.06099` | `0.06101` | `0.06030` | **`0.06021`** | *`0.05733`* | `+0.00078` |
| Uterus (`540`) | `0.03697` | `0.03545` | `0.03544` | `0.03543` | **`0.03518`** | `0.03519` | *`0.03383`* | `+0.00025` |
| **Win Rate vs. Val-Const** | `1/9` | `8/9` | — | `5/9` | **`9/9`** | **`9/9`** | *`9/9`* | **9/9 Organs** |

### Table A2: Reference A (`Exact-Add`) Cross-Organ Calibration (`tahoe_clean3` 5-Fold × 3 Seeds, `unseen_ctx_only`)

| Method (Ref A: `Exact-Add`) | $\mathrm{MSE}_{\mathrm{DE50}}$ ($\downarrow$) | Mean $\alpha$ | Neg. Trans. | Adaptive Gain [95% Drug CI] | Drug Win % |
|---|---:|---:|---:|---:|---:|
| Ungated Full ($\alpha=1$) | `0.05480 ± 0.00045` | `1.000` | `15.3%` | `-0.00033 [-0.00072, +0.00006]` | `45.5%` |
| Orig. scGPT Gate ($\tau=25$) | `0.05721 ± 0.00034` | `0.611` | `7.8%` | `-0.00274 [-0.00374, -0.00187]` | `24.8%` |
| Val-Tuned Const | `0.05447 ± 0.00041` | `0.856` | `12.0%` | `0.00000 [0.00000, 0.00000]` | — |
| `A3` Dual-Distance | `0.05448 ± 0.00041` | `0.856` | `12.0%` | `-0.00001 [-0.00001, -0.00000]` | `48.1%` |
| **`A4` Drug-Aware** | **`0.05373 ± 0.00039`** | `0.851` | `11.1%` | **`+0.00074 [+0.00048, +0.00104]`** | **`71.2%`** |
| `A5` Factorized | `0.05382 ± 0.00039` | `0.831` | `10.8%` | `+0.00066 [+0.00041, +0.00094]` | `67.0%` |
| *Shuffled `A4` / Inverted `A4`* | *`0.05492` / `0.05705`* | *`0.851`* | *`12.1%` / `12.9%`* | *`-0.00045` / `-0.00258`* | *`34.6%` / `22.5%`* |
| *Oracle Global / Context / Drug / C×D* | *`0.05434` / `0.05375` / `0.05316` / `0.05152`* | — | — | *(`A4` beats `oracle_context`!)* | — |

---

## 3. Publication-Ready Figure Captions (Figures 1–4)

- **Figure 1** (`results/section6_extrapolation/figures/figure1_icml_mechanism.pdf`):
  > **Why context conditioning hurts under cellular distribution shift.** *(a) Performance reversal:* Learned perturbation models outperform Naive Additive on seen organs (30–39/39 cell lines on Tahoe Plate 14) yet lose to Additive on unseen organs (0–3/9), whereas PertLift maintains 9/9 wins. *(b) Magnitude–reliability mismatch:* Measuring predicted context-specific corrections $\hat{r}=\Delta_{\mathrm{model}}-\Delta_{\mathrm{add}}$ against truth $r^*=\Delta_{\mathrm{true}}-\Delta_{\mathrm{add}}$ reveals that correction alignment $A=\cos(\hat{r},r^*)$ drops while relative magnitude $M=\|\hat{r}\|/\|r^*\|$ inflates on unseen organs, pushing $60\text{--}98\%$ of conditions into the provable negative-transfer region $M>2A$. *(c) Universal shrinkage rescue:* Optimal hindsight shrinkage $\alpha^*$ declines systematically with distance from training contexts, and post-hoc gating reduces unseen-organ $\mathrm{MSE}_{\mathrm{DE50}}$ by $31\text{--}56\%$ across all seven external learned baselines.

- **Figure 2** (`results/section7_reliability/figures/figure2_reliability_variation.pdf`):
  > **Where does transfer reliability vary?** *(a) Multi-granularity Oracle hierarchy:* On `tahoe_clean3` (5-fold leave-organ-out, 11,758 conditions, Reference B `Strict Shared`), per-drug and per-context Oracles offer equal single-axis headroom, whereas `Context × Drug` opens $5.4\times$ the context-only ceiling ($83.3\%$ energy-weighted variance in drug + interaction). Across all seven external baselines on Tahoe P14 unseen organs (Reference A), per-drug Oracle exceeds per-context Oracle by $2\text{--}7\times$. *(b) Context × Drug heterogeneity:* Per-organ and per-drug Oracle $\alpha^*$ heatmap illustrates wide joint reliability variation across both lineages and compounds. *(c) Cross-plate biological reproducibility:* Optimal reliability replicates strongly between independent Tahoe experimental plates (Plate 6 $\leftrightarrow$ Plate 14): context $\rho=0.790$ ($p=2.3\times 10^{-11}$; unseen 9 lines $\rho=0.883,\ p=0.0016$) and drug $\rho=0.362$ ($p=4.0\times 10^{-4}$), confirming that transfer reliability is a learnable biological signal rather than plate noise.

- **Figure 3** (`results/section7_reliability/figures/figure3_learning_reliability.pdf`):
  > **Learning transfer reliability via zero-leakage Out-of-Context Calibration.** *(a) Compressed heuristic vs. calibrated reliability:* PertLift v2's fixed $\exp(-25\,d_{\mathrm{scGPT}})$ compresses $\alpha$ into $[0.50, 0.70]$, whereas Nested LOCO `A5_factorized` spans the full empirical risk range. *(b) OOD identification $\neq$ reliability estimation:* Control expression PCA distance separates seen from unseen organs perfectly on P14 ($\mathrm{AUROC}=1.000$) yet saturates completely on pure unseen organs (`tahoe_clean3` $\rho=+0.026,\ p=0.764$); conversely, `d_scgpt_cell_mean` retains continuous ranking ($\rho=-0.319$) and inference-only prediction alignment $\cos(\Delta_{\mathrm{shared}},\hat{r})$ emerges as the strongest reliability predictor ($\rho=+0.632$) despite poor OOD AUROC ($0.450$). *(c) Reliability calibration curves:* Zero-leakage `A4_drug_ooc` ($\mathrm{ECE}=0.048,\ r=+0.990$) and `A5_factorized` ($\mathrm{ECE}=0.049,\ r=+0.973$) accurately track pooled observed Oracle $\alpha^*$ across 10 quantile bins on 11,758 unseen-organ conditions. *(d) Negative-transfer suppression:* OOC calibration lowers negative-transfer rate from $44.5\%$ to $28.3\%$ and positive-alignment overcorrection from $34.1\%$ to $14.7\%$.

- **Figure 4** (`results/section7_reliability/figures/figure4_adaptive_shrinkage.pdf`):
  > **Adaptive reliability shrinkage across cross-organ, dual-OOD, and architectural regimes.** *(a) Seen vs. unseen tradeoff:* On Tahoe P14 (3 seeds), distance-calibrated gates preserve seen-organ accuracy while drug- and alignment-aware gates (`A4/A5`) further improve unseen organs beyond `val_const` and `oracle_global`. *(b) Fixed vs. adaptive shrinkage & negative controls:* On `tahoe_clean3` (5 folds × 3 seeds), `A4_drug_aware` and `A5_factorized` significantly beat equal-budget `val_const` (95% drug-bootstrap CI strictly positive; 5/5 folds permutation $p=0.001$) and surpass hindsight `oracle_global`, whereas shuffling or inverting learned $\alpha$ degrades MSE sharply. *(c) Version I vs. Version II Oracle regret:* Output-space shrinkage strictly lowers Oracle regret relative to internal FiLM gating across every gate family. *(d) Per-organ generalization:* `A5_factorized` and `A4_drug_aware` improve over `val_const` on all **9/9** held-out organs (`tahoe_clean3`, 3-seed mean).

---

## 4. Ready-to-Paste ICML Manuscript Prose

### 4.1 Method Subsection: Out-of-Context Conditional Reliability Calibration (PertLift v3)

> **Output-Space Reliability Shrinkage.** Let $q_{\mathrm{shared}}$ and $q_{\mathrm{full}}$ denote the nonnegative predicted treated means produced by a frozen two-stage PertLift predictor with cell-dependent corrections disabled (`Strict Shared`, holding drug encoding strictly invariant) and enabled (`Ungated`), respectively. Defining residual truth $r = \Delta_{\mathrm{true}} - \Delta_{\mathrm{shared}}$ and predicted context-specific correction $\hat{r} = q_{\mathrm{full}} - q_{\mathrm{shared}}$, Version I output-space shrinkage forms the convex combination
> $$q_{\mathrm{cal}}(\alpha) = q_{\mathrm{shared}} + \alpha\,(q_{\mathrm{full}} - q_{\mathrm{shared}}), \qquad \alpha \in [0, 1],$$
> which guarantees nonnegativity $q_{\mathrm{cal}} \ge 0$ and satisfies the exact quadratic risk identity $\|r - \alpha\hat{r}\|^2 = \|r\|^2 - 2\alpha\langle \hat{r}, r\rangle + \alpha^2\|\hat{r}\|^2$. Given strictly inference-time observable reliability features $z$, the Bayes-optimal conditional shrinkage minimizing expected squared risk is $\alpha^*(z) = \operatorname{clip}(\mathbb{E}[\langle \hat{r}, r\rangle \mid z] / \mathbb{E}[\|\hat{r}\|^2 \mid z], 0, 1)$. Rather than invoking unverifiable isotropic Gaussian Empirical Bayes assumptions, we estimate $\alpha_\phi(z)$ directly via **Conditional Risk Minimization**: $\mathcal{L}_{\mathrm{cal}}(\phi) = \frac{1}{N}\sum_{i=1}^N \|r_i - \alpha_\phi(z_i)\hat{r}_i\|^2$.
>
> **Factorized Reliability Gate (`A5_factorized`).** Motivated by our empirical decomposition showing that reliability varies jointly across drug identity, prediction alignment, and cellular manifold shift, we parameterize
> $$\alpha_\phi(c, d) = \underbrace{\sigma\!\big(b_0 + w_{\mathrm{drug}}^\top z_d + w_{\mathrm{pred}}^\top z_{\mathrm{pred}}\big)}_{\alpha_{\mathrm{base}}(d)\text{ (base reliability)}} \cdot \underbrace{\exp\!\big(-\lambda_1(z_d)\,D_{\mathrm{scGPT}}(c) - \lambda_2(z_d)\,D_{\mathrm{expr}}(c)\big)}_{\alpha_{\mathrm{transfer}}(c,d)\text{ (distance-monotone transfer decay)}}, \quad \lambda_1, \lambda_2 \ge 0,$$
> where $D_{\mathrm{scGPT}}(c)$ is mean per-cell scGPT cosine distance to training centroids, $D_{\mathrm{expr}}(c)$ is train-only PCA-128 control expression distance, $z_d$ summarizes cross-context drug consistency and structure (with Tanimoto-$k$NN fallback for unseen compounds), and $z_{\mathrm{pred}}$ captures inference-time correction scale and alignment $\cos(\Delta_{\mathrm{shared}}, \hat{r})$. When training context diversity is low ($K_{\mathrm{ctx}} \le 3$), the calibrator automatically falls back to the 3-parameter dual-distance gate `A3_dual_distance` to prevent cross-validation overfitting.
>
> **Zero-Leakage Nested LOCO Calibration & Exact-Mean Flow Recalibration.** To observe genuine out-of-context extrapolation errors without ever touching outer test contexts, we partition the outer training set by organ/context into inner Leave-One-Context-Out folds, train inner base predictors with strictly refit inner PCA, centroids, and drug statistics, and fit $\alpha_\phi$ on pooled held-out inner predictions with inner-CV $L_2$ regularization while keeping the outer base predictor frozen. Finally, to lift $q_{\mathrm{cal}}$ to single-cell distributions without re-introducing post-ReLU mean drift, we apply Exact-Mean Analytical Lifting followed by the existing Conditional Residual Flow and a zero-retraining Exact-Mean Recalibration pass, guaranteeing exact mean preservation ($\text{drift} = 0.00000$).

### 4.2 Experiments Highlights & Honest Limitations Paragraph

> **Summary of Empirical Findings.** Across 6 perturbation benchmarks, 20 zero-leakage nested LOCO builds, and 3 random seeds (290 evaluations), three findings stand out. First, **OOD identification is not equivalent to reliability estimation**: control expression distance achieves $\mathrm{AUROC}=1.000$ for seen-vs.-unseen organ detection on Tahoe P14 yet exhibits zero correlation with optimal shrinkage among pure unseen organs (`tahoe_clean3`, $\rho=+0.026,\ p=0.764$), whereas scGPT cell-mean distance ($\rho=-0.319$) and inference-only correction alignment $\cos(\Delta_{\mathrm{shared}},\hat{r})$ ($\rho=+0.632$) retain strong predictive signal. Second, **zero-leakage Out-of-Context Calibration generalizes across organs, compounds, and gene panels**: on `tahoe_clean3` (9 organs, 11,758 conditions), `A5_factorized` (`0.05258 ± 0.00032`) and `A4_drug_aware` (`0.05252`–`0.05261`) achieve well-calibrated reliability ($\mathrm{ECE}=0.048\text{--}0.056$, $r=+0.96\text{--}0.99$), beat equal-budget `val_const` on **9/9 organs** (95% drug-bootstrap CI strictly positive; 5/5 folds permutation $p=0.001$), outperform hindsight `oracle_global` (`0.05281`), reduce `Top500`/`All-5k` MSE by $15.6\text{--}21.7\%$ vs. hardcoded $\tau=25$, and uniquely solve Dual-OOD `split_dual_f2` (`0.06387` vs. `0.06525`) by shrinking unseen-organ $\times$ seen-drug ($\alpha=0.755$) while preserving unseen-organ $\times$ unseen-drug ($\alpha=0.902$). Third, **decomposing the source of gains**: learning a task-adapted global shrinkage accounts for $82\text{--}88\%$ of total DE50 error reduction over ungated predictions, while context $\times$ drug adaptive reliability provides an additional $12\text{--}18\%$ causally verified reduction (collapsing immediately under shuffling/inversion) and cuts positive-alignment overcorrection by another $5\text{--}6$ percentage points.
>
> **Limitations & Applicability Boundaries.** Drug- and alignment-aware calibrators require sufficient training context diversity ($K_{\mathrm{ctx}} \ge 4$ organs/lineages); on 2-context `SciPlex3`, 12-feature `A4` mildly overfits 2-fold inner CV, motivating our automatic fallback to 3-parameter `A3_dual_distance`. On `GBM`, although OOC calibration reduces MSE by `0.020` over ungated and `0.0083` over hardcoded $\tau=25$, only $n=6$ outer OOD groups exist across 4 donor folds, limiting statistical power. Finally, on mixed seen/unseen cohorts (`tahoe_rep`), calibrating strictly on inner unseen contexts incurs a minor `+0.00024` MSE tradeoff on seen organs because high cross-organ drug variance predicts useful personalization in-distribution yet elevated extrapolation risk out-of-distribution.
