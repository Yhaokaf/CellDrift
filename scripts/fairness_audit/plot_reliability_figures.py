#!/usr/bin/env python3
"""Phase 5: Generate ICML-Quality Figures 2, 3, and 4 (PDF, SVG, 300-DPI PNG).

Style:
  - Subtle light-gray axes facecolor (#F7F8FA), clean spines, light dashed grid
  - Low-saturation blue / brick-red / slate / sage / plum scientific palette
  - Strictly faithful to measured data (reports negative & mixed findings transparently)

Figures:
  - Figure 2: Where Does Reliability Vary?
      (a) Global / Context / Drug / Context-Drug Oracle Gap (+ Variance Decomposition)
      (b) Cell x Drug Oracle Reliability Heatmap (Seen vs Unseen Organs)
      (c) Cross-Plate Reliability Consistency (Plate 6 vs Plate 14)
  - Figure 3: Learning Transfer Reliability
      (a) Original scGPT Gate vs OOC-Calibrated Gate (vs Observed Pooled Oracle)
      (b) Expression Distance vs Oracle Shrinkage (OOD Detection != Reliability Estimation)
      (c) Predicted Reliability vs Observed Reliability (Calibration Curve)
      (d) Negative Transfer & Positive-Alignment Overcorrection Reduction
  - Figure 4: Adaptive Shrinkage under Context Shift
      (a) Seen vs Unseen Performance (3-seed Mean +/- Std)
      (b) Fixed vs Adaptive Shrinkage (Adaptive Gain + Cluster-Bootstrap CIs + Shuffled/Inverted Controls)
      (c) Oracle Regret Across Gate Hierarchy (Version I vs Version II)
      (d) Per-Organ Generalization Across All 9 Held-Out Organs (tahoe_clean3 5-Fold)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scipy.stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scripts" / "fairness_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.reliability import solve_pooled_oracle_alpha  # noqa: E402

TABLES = ROOT / "results" / "section7_reliability" / "tables"
FIGS = ROOT / "results" / "section7_reliability" / "figures"
CACHES = ROOT / "outputs" / "section7_reliability" / "caches"
PREDS = ROOT / "outputs" / "section7_reliability" / "predictions"

# Low-saturation ICML palette
C_BLUE = "#3B6E9C"
C_BLUE_LT = "#7DA3C4"
C_RED = "#C45B56"
C_RED_LT = "#DE918D"
C_SAGE = "#5A8F7B"
C_PLUM = "#7E6B9B"
C_OCHRE = "#C99345"
C_SLATE = "#5B6573"
C_GRAY = "#A9B2BD"
BG_PANEL = "#F7F8FA"


def set_icml_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.facecolor": BG_PANEL,
        "figure.facecolor": "white",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "grid.color": "#DCDFE4",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_ax(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.8)


def save_multi(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.svg", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved figure] {out_stem}.{{pdf,svg,png}}", flush=True)


# =============================================================================
# Figure 2: Where Does Reliability Vary?
# =============================================================================
def plot_figure2() -> None:
    df_orc = pd.read_csv(TABLES / "phase1_oracle_hierarchy.csv")
    df_vd = pd.read_csv(TABLES / "phase1_variance_decomposition.csv")
    df_cp = pd.read_csv(TABLES / "phase1_cross_plate_consistency_pairs.csv")
    df_p14 = pd.read_parquet(CACHES / "tahoe_rep_split2_s1327" / "features.parquet")
    df_p14 = df_p14[df_p14["plate_num"] == 14].copy()

    fig = plt.figure(figsize=(14.2, 4.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.32, 1.02], wspace=0.40)

    # --- Panel (a): Oracle Hierarchy + Variance Decomposition ---
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid_axis="y")
    levels = ["ungated_one", "oracle_global", "oracle_context", "oracle_drug", "oracle_context_drug"]
    lvl_labels = ["Ungated\n(α=1)", "Global\nOracle", "Context\nOracle", "Drug\nOracle", "Ctx×Drug\nOracle"]
    cohorts = [
        ("tahoe_rep_p14", "all", "Tahoe P14 (All)", C_BLUE),
        ("tahoe_rep_p14", "unseen", "Tahoe P14 (Unseen)", C_RED),
        ("tahoe_clean3_5fold", "all", "Tahoe Clean3 (5-Fold)", C_SAGE),
    ]
    x = np.arange(len(levels))
    w = 0.25
    for idx, (coh, sub, lbl, col) in enumerate(cohorts):
        vals = []
        for lv in levels:
            r = df_orc[(df_orc["cohort"] == coh) & (df_orc["subset"] == sub) & (df_orc["ref_tag"] == "refB") & (df_orc["oracle_level"] == lv)]
            vals.append(float(r["mse_de50"].iloc[0]) if len(r) else np.nan)
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl)
        if idx == 1:
            for j, b in enumerate(bars):
                if j in (0, 1, 4):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0004, f"{vals[j]:.3f}", ha="center", va="bottom", fontsize=5.8, color=C_RED, fontweight="bold")
        elif idx == 2:
            for j, b in enumerate(bars):
                if j in (0, 1, 4):
                    ax.text(b.get_x() + b.get_width() / 2 + 0.02, b.get_height() + 0.0004, f"{vals[j]:.3f}", ha="center", va="bottom", fontsize=5.8, color=C_SAGE, fontweight="bold")

    # Add concise variance decomposition callout box
    vd_c3 = df_vd[(df_vd["cohort"] == "tahoe_clean3_5fold") & (df_vd["ref_tag"] == "refB") & (df_vd["weighting"] == "energy_weighted")]
    vd_p14u = df_vd[(df_vd["cohort"] == "tahoe_rep_p14") & (df_vd["subset"] == "unseen") & (df_vd["ref_tag"] == "refB") & (df_vd["weighting"] == "energy_weighted")]
    txt_lines = ["Energy-weighted α* Variance (Ref B):"]
    if len(vd_p14u):
        r = vd_p14u.iloc[0]
        txt_lines.append(f"P14 Unseen: Ctx {100*r['r2_context_unique']:.1f}% | Drug {100*r['r2_drug_unique']:.1f}% | Int+Res {100*r['r2_interaction_residual']:.1f}%")
    if len(vd_c3):
        r = vd_c3.iloc[0]
        txt_lines.append(f"Clean3 5F:  Ctx {100*r['r2_context_unique']:.1f}% | Drug {100*r['r2_drug_unique']:.1f}% | Int+Res {100*r['r2_interaction_residual']:.1f}%")
    ax.text(0.02, 0.97, "\n".join(txt_lines), transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D5DD", alpha=0.92))

    ax.set_xticks(x)
    ax.set_xticklabels(lvl_labels)
    ax.set_ylabel("DE50 MSE (Ref B: Strict Shared)")
    ax.set_ylim(0.028, 0.064)
    ax.set_title("(a) Multi-Granularity Oracle Gap")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D0D5DD")

    # --- Panel (b): Cell x Drug Oracle Reliability Heatmap ---
    ax = fig.add_subplot(gs[0, 1])
    piv = df_p14.pivot_table(index="cell_line", columns="drug", values="refB_de50_alpha_oracle", aggfunc="mean")
    # Pick top 24 drugs by mean correction energy (e_hh) so heatmap shows informative high-signal drugs
    top_drugs = df_p14.groupby("drug")["refB_de50_e_hh"].mean().sort_values(ascending=False).head(24).index.tolist()
    # Order drugs by their pooled reliability
    drug_ord = df_p14[df_p14["drug"].isin(top_drugs)].groupby("drug")["refB_de50_alpha_oracle"].mean().sort_values().index.tolist()
    # Order cell lines: Unseen organs first (sorted by mean alpha), then Seen organs (sorted by mean alpha)
    ct_meta = df_p14.groupby("cell_line").agg(unseen=("is_unseen_organ", "max"), a=("refB_de50_alpha_oracle", "mean")).reset_index()
    ct_unseen = ct_meta[ct_meta["unseen"]].sort_values("a")["cell_line"].tolist()
    ct_seen = ct_meta[~ct_meta["unseen"]].sort_values("a")["cell_line"].tolist()
    # Subsample every 2nd seen line if needed or show all 48! All 48 lines fit cleanly!
    ct_ord = ct_unseen + ct_seen
    mat = piv.reindex(index=ct_ord, columns=drug_ord).to_numpy(dtype=float)

    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.axhline(len(ct_unseen) - 0.5, color="#1F2937", linewidth=1.6, linestyle="-")
    ax.text(-0.6, len(ct_unseen) / 2 - 0.5, "Unseen\n(9 lines)", ha="right", va="center", fontsize=7.2, color=C_RED, fontweight="bold")
    ax.text(-0.6, len(ct_unseen) + len(ct_seen) / 2, "Seen Organs\n(39 lines)", ha="right", va="center", fontsize=7.2, color=C_BLUE, fontweight="bold")
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, len(drug_ord), 3))
    ax.set_xticklabels([drug_ord[i][:10] for i in range(0, len(drug_ord), 3)], rotation=45, ha="right", fontsize=6.5)
    ax.set_xlabel("Top 24 High-Energy Drugs (sorted by mean α*)")
    ax.set_title("(b) Cell × Drug Oracle Reliability α* (Tahoe P14)")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label(r"Oracle $\alpha^*_{c,d}$", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)

    # --- Panel (c): Cross-Plate Consistency (P6 vs P14) ---
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax)
    all48 = df_cp[(df_cp["kind"] == "all48_context_p6truth") & (df_cp["ref_tag"] == "refB")].copy()
    u9 = df_cp[(df_cp["kind"] == "unseen9_context") & (df_cp["ref_tag"] == "refB")].copy()
    u9_set = set(u9["key"].astype(str))
    seen39 = all48[~all48["key"].astype(str).isin(u9_set)]

    ax.plot([0.1, 0.92], [0.1, 0.92], linestyle="--", color="#9CA3AF", linewidth=1.0, zorder=1)
    ax.scatter(seen39["alpha_p6"], seen39["alpha_p14"], s=28, color=C_BLUE, alpha=0.72, edgecolors="white", linewidth=0.4, label=f"Seen lines (n={len(seen39)})", zorder=3)
    ax.scatter(u9["alpha_p6"], u9["alpha_p14"], s=50, color=C_RED, marker="D", alpha=0.92, edgecolors="white", linewidth=0.5, label=f"Unseen lines (n={len(u9)})", zorder=4)

    r_all, p_all = sp_stats.spearmanr(all48["alpha_p6"], all48["alpha_p14"])
    r_u9, p_u9 = sp_stats.spearmanr(u9["alpha_p6"], u9["alpha_p14"])
    dr_all = df_cp[(df_cp["kind"] == "all48_drug_p6truth") & (df_cp["ref_tag"] == "refB")]
    r_dr, p_dr = sp_stats.spearmanr(dr_all["alpha_p6"], dr_all["alpha_p14"]) if len(dr_all) > 3 else (np.nan, np.nan)

    ann = (
        f"Context $\\alpha_c$ (48 lines):\n  $\\rho$ = {r_all:.3f} (p = {p_all:.1e})\n"
        f"Unseen $\\alpha_c$ (9 lines):\n  $\\rho$ = {r_u9:.3f} (p = {p_u9:.4f})\n"
        f"Drug $\\alpha_d$ (92 drugs):\n  $\\rho$ = {r_dr:.3f} (p = {p_dr:.1e})"
    )
    ax.text(0.04, 0.96, ann, transform=ax.transAxes, va="top", ha="left", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D5DD", alpha=0.92))
    ax.set_xlim(0.14, 0.90)
    ax.set_ylim(0.14, 0.90)
    ax.set_xlabel(r"Plate 6 Pooled Oracle $\alpha_c$")
    ax.set_ylabel(r"Plate 14 Pooled Oracle $\alpha_c$")
    ax.set_title("(c) Cross-Plate Replicate Consistency")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D5DD")

    fig.suptitle("Figure 2. Where Does Transfer Reliability Vary?", fontsize=11, fontweight="bold", y=1.02)
    save_multi(fig, FIGS / "figure2_reliability_variation")


# =============================================================================
# Helpers to load pooled Clean3 5-fold and P14 per-group predictions
# =============================================================================
def _load_clean3_pooled(regime_filter: str = "unseen_ctx_only", seed: int = 1327) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pgs, fts = [], []
    for sp in ("split", "split2", "split3", "split4", "split5"):
        pf = PREDS / f"tahoe_clean3_{sp}_s{seed}_output_space_refB_de50_{regime_filter}_per_group.parquet"
        ff = CACHES / f"tahoe_clean3_{sp}_s{seed}" / "features.parquet"
        if pf.exists() and ff.exists():
            p = pd.read_parquet(pf)
            f = pd.read_parquet(ff)
            assert len(p) == len(f)
            pgs.append(p)
            fts.append(f)
    if not pgs:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(pgs, ignore_index=True), pd.concat(fts, ignore_index=True)


def _calibration_bins(alpha_pred: np.ndarray, e_hr: np.ndarray, e_hh: np.ndarray, n_bins: int = 8) -> pd.DataFrame:
    valid = np.isfinite(alpha_pred)
    a = alpha_pred[valid]
    if len(a) < 40 or np.std(a) < 1e-6:
        return pd.DataFrame()
    qs = np.unique(np.quantile(a, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) < 3:
        return pd.DataFrame()
    b_ids = np.digitize(a, qs[1:-1], right=True)
    rows = []
    idx_all = np.flatnonzero(valid)
    for b in range(len(qs) - 1):
        m = b_ids == b
        if m.sum() < 10:
            continue
        ii = idx_all[m]
        obs = float(solve_pooled_oracle_alpha(e_hr[ii], e_hh[ii])[0])
        # Bootstrap SE of pooled oracle inside bin
        rng = np.random.default_rng(100 + b)
        bs = []
        for _ in range(200):
            bi = rng.choice(ii, size=len(ii), replace=True)
            bs.append(float(solve_pooled_oracle_alpha(e_hr[bi], e_hh[bi])[0]))
        rows.append({
            "pred": float(np.mean(alpha_pred[ii])),
            "obs": obs,
            "obs_se": float(np.std(bs)),
            "n": int(len(ii)),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Figure 3: Learning Transfer Reliability
# =============================================================================
def plot_figure3() -> None:
    df_c3_pg, df_c3_ft = _load_clean3_pooled("unseen_ctx_only", seed=1327)
    p14_pg = pd.read_parquet(PREDS / "tahoe_rep_split2_s1327_output_space_refB_de50_unseen_ctx_only_per_group.parquet")
    p14_ft = pd.read_parquet(CACHES / "tahoe_rep_split2_s1327" / "features.parquet")
    p14_ft = p14_ft[p14_ft["plate_num"] == 14].reset_index(drop=True)
    df_grand = pd.read_csv(TABLES / "summary_grand_mean_std.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # --- (a) Original scGPT Gate vs Calibrated Gate vs Observed Pooled Oracle across d_scgpt deciles ---
    ax = axes[0, 0]
    style_ax(ax)
    d = df_c3_ft["d_scgpt_cell_mean"].to_numpy(dtype=float)
    qs = np.quantile(d, np.linspace(0.0, 1.0, 9))
    b_ids = np.digitize(d, qs[1:-1], right=True)
    xs, y_obs, y_se, y_orig, y_a2, y_a4 = [], [], [], [], [], []
    e_hr = df_c3_ft["refB_de50_e_hr"].to_numpy(dtype=float)
    e_hh = df_c3_ft["refB_de50_e_hh"].to_numpy(dtype=float)
    for b in range(8):
        ii = np.flatnonzero(b_ids == b)
        if len(ii) < 20:
            continue
        xs.append(float(np.mean(d[ii])))
        y_obs.append(float(solve_pooled_oracle_alpha(e_hr[ii], e_hh[ii])[0]))
        rng = np.random.default_rng(b)
        y_se.append(float(np.std([solve_pooled_oracle_alpha(e_hr[rng.choice(ii, len(ii), True)], e_hh[rng.choice(ii, len(ii), True)])[0] for _ in range(150)])))
        y_orig.append(float(np.mean(df_c3_pg["alpha_orig_scgpt_gate_tau25"].to_numpy()[ii])))
        y_a2.append(float(np.mean(df_c3_pg["alpha_A2_scgpt_cell"].to_numpy()[ii])))
        y_a4.append(float(np.mean(df_c3_pg["alpha_A4_drug_aware"].to_numpy()[ii])))
    ax.errorbar(xs, y_obs, yerr=1.96 * np.array(y_se), fmt="o-", color="#1F2937", linewidth=1.6, markersize=5, capsize=2.5, label="Observed Pooled Oracle α*")
    ax.plot(xs, y_orig, "s--", color=C_RED, linewidth=1.5, markersize=4.5, label="Orig scGPT Gate (exp(-25 d))")
    ax.plot(xs, y_a2, "^-", color=C_BLUE, linewidth=1.6, markersize=5, label="OOC A2 (scGPT Cell)")
    ax.plot(xs, y_a4, "D-", color=C_SAGE, linewidth=1.6, markersize=4.5, label="OOC A4 (Drug+Pred+Dist)")
    ax.set_xlabel("scGPT Cell-Level Nearest-Centroid Cosine Distance")
    ax.set_ylabel("Shrinkage Coefficient α")
    ax.set_ylim(0.35, 0.90)
    ax.set_title("(a) Original Heuristic vs OOC-Calibrated Gate (Clean3 5-Fold)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D0D5DD")

    # --- (b) Expression Distance vs Oracle Shrinkage (P14 vs Clean3: OOD ID != Reliability) ---
    ax = axes[0, 1]
    style_ax(ax)
    # Context-level pooled oracle on P14 (Seen vs Unseen) and Clean3 (All Unseen)
    def _ctx_pooled(df_f: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for ct, sub in df_f.groupby("cell_type"):
            a_p = float(solve_pooled_oracle_alpha(sub["refB_de50_e_hr"].to_numpy(), sub["refB_de50_e_hh"].to_numpy())[0])
            rows.append({
                "cell_type": ct,
                "d_expr": float(sub["d_expr_pca128_cos"].mean()),
                "d_scgpt": float(sub["d_scgpt_cell_mean"].mean()),
                "unseen": bool(sub["is_unseen_organ"].iloc[0]),
                "alpha": a_p,
            })
        return pd.DataFrame(rows)

    cp_p14 = _ctx_pooled(p14_ft)
    cp_c3 = _ctx_pooled(df_c3_ft)
    ax.scatter(cp_p14[~cp_p14["unseen"]]["d_expr"], cp_p14[~cp_p14["unseen"]]["alpha"], s=26, color=C_BLUE, alpha=0.65, edgecolors="white", linewidth=0.3, label="P14 Seen Organs (39 lines)")
    ax.scatter(cp_p14[cp_p14["unseen"]]["d_expr"], cp_p14[cp_p14["unseen"]]["alpha"], s=46, color=C_RED, marker="D", alpha=0.90, edgecolors="white", linewidth=0.4, label="P14 Unseen Organs (9 lines)")
    ax.scatter(cp_c3["d_expr"], cp_c3["alpha"], s=24, color=C_SLATE, marker="^", alpha=0.42, label="Clean3 Pure Unseen (135 folds×lines)")

    r_p14, _ = sp_stats.spearmanr(cp_p14["d_expr"], cp_p14["alpha"])
    r_p14u, _ = sp_stats.spearmanr(cp_p14[cp_p14["unseen"]]["d_expr"], cp_p14[cp_p14["unseen"]]["alpha"])
    r_c3, p_c3 = sp_stats.spearmanr(cp_c3["d_expr"], cp_c3["alpha"])
    ann = (
        f"P14 All (OOD AUROC=1.00): ρ = {r_p14:.3f}\n"
        f"P14 Unseen (Liver/Panc):  ρ = {r_p14u:.3f}\n"
        f"Clean3 Pure Unseen:       ρ = {r_c3:+.3f} (p={p_c3:.2f})\n"
        f"→ Expression dist separates Seen/Unseen\n   but saturates among unseen organs"
    )
    ax.text(0.03, 0.04, ann, transform=ax.transAxes, va="bottom", ha="left", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D5DD", alpha=0.92))
    ax.set_xlabel("Control Expression PCA-128 Cosine Distance")
    ax.set_ylabel("Context-Level Pooled Oracle α_c")
    ax.set_ylim(0.15, 0.98)
    ax.set_title("(b) OOD Detection ≠ Reliability Estimation")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D5DD", fontsize=6.8)

    # --- (c) Predicted Reliability vs Observed Reliability (Calibration Curve) ---
    ax = axes[1, 0]
    style_ax(ax)
    ax.plot([0.25, 0.95], [0.25, 0.95], "--", color="#9CA3AF", linewidth=1.1, label="Perfect calibration (y = x)")
    cal_specs = [
        ("orig_scgpt_gate_tau25", "Orig scGPT (τ=25)", C_RED, "s--"),
        ("A3_dual_distance", "OOC A3 (Dual Dist)", C_BLUE, "^-"),
        ("A4_drug_aware", "OOC A4 (Drug+Pred+Dist)", C_SAGE, "o-"),
        ("A5_factorized", "OOC A5 (Factorized)", C_PLUM, "D-"),
    ]
    for col_m, lbl, col, fmt in cal_specs:
        if f"alpha_{col_m}" not in df_c3_pg.columns:
            continue
        cb = _calibration_bins(df_c3_pg[f"alpha_{col_m}"].to_numpy(dtype=float), e_hr, e_hh, n_bins=8)
        if len(cb) == 0:
            continue
        ece = float(np.average(np.abs(cb["pred"] - cb["obs"]), weights=cb["n"]))
        ax.errorbar(cb["pred"], cb["obs"], yerr=1.96 * cb["obs_se"], fmt=fmt, color=col, linewidth=1.5, markersize=4.5, capsize=2.0, label=f"{lbl} (ECE={ece:.3f})")
    ax.set_xlim(0.32, 0.92)
    ax.set_ylim(0.32, 0.92)
    ax.set_xlabel("Predicted Reliability α̂ (OOC-Calibrated)")
    ax.set_ylabel("Observed Pooled Oracle α* (Clean3 5-Fold)")
    ax.set_title("(c) Reliability Calibration Curve (Zero-Leakage)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D5DD", fontsize=6.9)

    # --- (d) Negative Transfer & Positive-Alignment Overcorrection Reduction ---
    ax = axes[1, 1]
    style_ax(ax, grid_axis="y")
    # Use P14 Unseen (3-seed mean) and Clean3 5-Fold (3-seed mean) from summary_grand_mean_std.csv
    methods_d = [
        ("ungated_full", "Ungated\n(α=1)"),
        ("val_tuned_best_const", "Val-Const"),
        ("orig_scgpt_gate_tau25", "Orig\nscGPT"),
        ("A2_scgpt_cell", "A2\nscGPT"),
        ("A3_dual_distance", "A3\nDual"),
        ("A4_drug_ooc", "A4\nDrug"),
        ("A4_drug_aware", "A4\nFull"),
        ("A5_factorized", "A5\nFact"),
    ]
    p14_sub = df_grand[(df_grand["cohort_key"] == "tahoe_rep") & (df_grand["version"] == "output_space") & (df_grand["ref_tag"] == "refB") & (df_grand["panel"] == "de50") & (df_grand["loss_type"] == "direct_risk") & (df_grand["regime_filter"] == "unseen_ctx_only") & (df_grand["subset"] == "unseen")]
    c3_sub = df_grand[(df_grand["cohort_key"] == "tahoe_clean3") & (df_grand["version"] == "output_space") & (df_grand["ref_tag"] == "refB") & (df_grand["panel"] == "de50") & (df_grand["loss_type"] == "direct_risk") & (df_grand["regime_filter"] == "unseen_ctx_only") & (df_grand["subset"] == "all")]

    x = np.arange(len(methods_d))
    w = 0.36
    nt_p14 = [100 * float(p14_sub[p14_sub["method"] == m]["neg_transfer_rate_mean"].iloc[0]) if len(p14_sub[p14_sub["method"] == m]) else np.nan for m, _ in methods_d]
    nt_c3 = [100 * float(c3_sub[c3_sub["method"] == m]["neg_transfer_rate_mean"].iloc[0]) if len(c3_sub[c3_sub["method"] == m]) else np.nan for m, _ in methods_d]
    b1 = ax.bar(x - w / 2, nt_p14, width=w, color=C_RED, edgecolor="white", linewidth=0.5, label="Tahoe P14 Unseen (9 lines)")
    b2 = ax.bar(x + w / 2, nt_c3, width=w, color=C_BLUE, edgecolor="white", linewidth=0.5, label="Tahoe Clean3 5-Fold (9 organs)")
    for bars, col, dx in ((b1, C_RED, -0.02), (b2, C_BLUE, 0.04)):
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                ax.text(b.get_x() + b.get_width() / 2 + dx, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=5.6, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in methods_d])
    ax.set_ylabel("Negative Transfer Rate vs Strict Shared (%)")
    ax.set_ylim(0, max(np.nanmax(nt_p14), np.nanmax(nt_c3)) + 12)
    ax.set_title("(d) Negative Transfer Rate Reduction")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D5DD")

    fig.suptitle("Figure 3. Learning Transfer Reliability via Out-of-Context Calibration", fontsize=11, fontweight="bold", y=0.98)
    save_multi(fig, FIGS / "figure3_learning_reliability")


# =============================================================================
# Figure 4: Adaptive Shrinkage under Context Shift
# =============================================================================
def plot_figure4() -> None:
    df_grand = pd.read_csv(TABLES / "summary_grand_mean_std.csv")
    df_raw = pd.read_csv(TABLES / "all_runs_summary_raw.csv")
    df_org = pd.read_csv(TABLES / "breakdown_per_organ.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.42)

    # --- (a) Seen vs Unseen Performance on Tahoe P14 (3-seed mean +/- std) ---
    ax = axes[0, 0]
    style_ax(ax, grid_axis="y")
    p14_g = df_grand[(df_grand["cohort_key"] == "tahoe_rep") & (df_grand["version"] == "output_space") & (df_grand["ref_tag"] == "refB") & (df_grand["panel"] == "de50") & (df_grand["loss_type"] == "direct_risk") & (df_grand["regime_filter"] == "unseen_ctx_only")]
    m_list = [
        ("shared_strict_only", "Shared\nOnly"),
        ("ungated_full", "Ungated"),
        ("val_tuned_best_const", "Val-Const"),
        ("orig_scgpt_gate_tau25", "Orig\nscGPT"),
        ("A2_scgpt_cell", "A2\nscGPT"),
        ("A3_dual_distance", "A3\nDual"),
        ("A4_drug_ooc", "A4\nDrug"),
        ("A4_drug_aware", "A4\nFull"),
        ("A5_factorized", "A5\nFact"),
    ]
    x = np.arange(len(m_list))
    w = 0.36
    for idx, (sub_k, lbl, col) in enumerate([("seen", "Seen Organs (39 lines)", C_BLUE), ("unseen", "Unseen Organs (9 lines)", C_RED)]):
        s_df = p14_g[p14_g["subset"] == sub_k]
        means = [float(s_df[s_df["method"] == m]["mse_target_mean"].iloc[0]) if len(s_df[s_df["method"] == m]) else np.nan for m, _ in m_list]
        stds = [float(s_df[s_df["method"] == m]["mse_target_std"].iloc[0]) if len(s_df[s_df["method"] == m]) else 0.0 for m, _ in m_list]
        ax.bar(x + (idx - 0.5) * w, means, yerr=stds, width=w, color=col, edgecolor="white", linewidth=0.5, capsize=2, error_kw={"elinewidth": 0.9}, label=lbl)
        # Add Oracle Ctx×Drug dashed reference line
        orc_row = s_df[s_df["method"] == "oracle_context_drug"]
        if len(orc_row):
            ov = float(orc_row["mse_target_mean"].iloc[0])
            ax.axhline(ov, color=col, linestyle=":", linewidth=1.1, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_list], fontsize=7.2)
    ax.set_ylabel("DE50 MSE (3-Seed Mean ± Std)")
    ax.set_ylim(0.030, 0.052)
    ax.set_title("(a) Seen vs Unseen Organ Performance (Tahoe P14)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D5DD")

    # --- (b) Fixed vs Adaptive Shrinkage: Adaptive Gain vs Val-Const + Negative Controls ---
    ax = axes[0, 1]
    style_ax(ax, grid_axis="x")
    # Compare adaptive gain on Clean3 5-Fold (3-seed mean) and P14 Unseen (3-seed mean)
    c3_g = df_grand[(df_grand["cohort_key"] == "tahoe_clean3") & (df_grand["version"] == "output_space") & (df_grand["ref_tag"] == "refB") & (df_grand["panel"] == "de50") & (df_grand["loss_type"] == "direct_risk") & (df_grand["regime_filter"] == "unseen_ctx_only") & (df_grand["subset"] == "all")]
    p14_u = p14_g[p14_g["subset"] == "unseen"]
    gain_methods = [
        ("A4_drug_aware", "A4 Full (Drug+Pred)"),
        ("A5_factorized", "A5 Factorized"),
        ("A4_pred_only", "A4 Pred+Dist"),
        ("A4_drug_ooc", "A4 Drug+Dist"),
        ("A3_dual_distance", "A3 Dual Distance"),
        ("A2_scgpt_cell", "A2 scGPT Cell"),
        ("orig_scgpt_gate_tau25", "Orig scGPT (τ=25)"),
        ("shuffled_A4_drug_aware", "Shuffled A4 (Ctrl)"),
        ("inverted_A4_drug_aware", "Inverted A4 (Ctrl)"),
    ]
    y = np.arange(len(gain_methods))
    h = 0.34
    g_p14 = [1e3 * float(p14_u[p14_u["method"] == m]["adaptive_gain_mean"].iloc[0]) if len(p14_u[p14_u["method"] == m]) else np.nan for m, _ in gain_methods]
    s_p14 = [1e3 * float(p14_u[p14_u["method"] == m]["adaptive_gain_std"].iloc[0]) if len(p14_u[p14_u["method"] == m]) else 0.0 for m, _ in gain_methods]
    g_c3 = [1e3 * float(c3_g[c3_g["method"] == m]["adaptive_gain_mean"].iloc[0]) if len(c3_g[c3_g["method"] == m]) else np.nan for m, _ in gain_methods]
    s_c3 = [1e3 * float(c3_g[c3_g["method"] == m]["adaptive_gain_std"].iloc[0]) if len(c3_g[c3_g["method"] == m]) else 0.0 for m, _ in gain_methods]

    ax.axvline(0.0, color="#1F2937", linewidth=1.0)
    ax.barh(y - h / 2, g_p14, xerr=s_p14, height=h, color=C_RED, alpha=0.88, edgecolor="white", capsize=2, label="Tahoe P14 Unseen (3-seed)")
    ax.barh(y + h / 2, g_c3, xerr=s_c3, height=h, color=C_BLUE, alpha=0.88, edgecolor="white", capsize=2, label="Tahoe Clean3 5-Fold (3-seed)")
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in gain_methods], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Adaptive Gain vs Val-Tuned Constant (×10⁻³ DE50 MSE; >0 better)")
    ax.set_title("(b) Fixed vs Adaptive Shrinkage & Negative Controls")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D5DD", fontsize=7.0)

    # --- (c) Oracle Regret Across Hierarchy (Version I vs Version II on Clean3 5-Fold) ---
    ax = axes[1, 0]
    style_ax(ax, grid_axis="y")
    c3_v1 = df_grand[(df_grand["cohort_key"] == "tahoe_clean3") & (df_grand["version"] == "output_space") & (df_grand["ref_tag"] == "refB") & (df_grand["panel"] == "de50") & (df_grand["loss_type"] == "direct_risk") & (df_grand["regime_filter"] == "unseen_ctx_only") & (df_grand["subset"] == "all")]
    c3_v2 = df_grand[(df_grand["cohort_key"] == "tahoe_clean3") & (df_grand["version"] == "internal") & (df_grand["ref_tag"] == "refB") & (df_grand["panel"] == "de50") & (df_grand["loss_type"] == "internal_spline_risk") & (df_grand["regime_filter"] == "unseen_ctx_only") & (df_grand["subset"] == "all")]
    reg_m = [
        ("ungated_full", "Ungated"),
        ("val_tuned_best_const", "Val-Const"),
        ("orig_scgpt_gate_tau25", "Orig\nscGPT"),
        ("A2_scgpt_cell", "A2\nscGPT"),
        ("A3_dual_distance", "A3\nDual"),
        ("A4_drug_ooc", "A4\nDrug"),
        ("A4_drug_aware", "A4\nFull"),
        ("A5_factorized", "A5\nFact"),
        ("A6_nonlinear_monotone", "A6\nMLP"),
    ]
    xr = np.arange(len(reg_m))
    v1_vals = [1e3 * float(c3_v1[c3_v1["method"] == m]["oracle_regret_cd_mean"].iloc[0]) if len(c3_v1[c3_v1["method"] == m]) else np.nan for m, _ in reg_m]
    v2_vals = [1e3 * float(c3_v2[c3_v2["method"] == m]["oracle_regret_cd_mean"].iloc[0]) if len(c3_v2[c3_v2["method"] == m]) else np.nan for m, _ in reg_m]
    ax.plot(xr, v1_vals, "o-", color=C_BLUE, linewidth=1.8, markersize=5.5, label="Version I: Output-Space Shrinkage")
    ax.plot(xr, v2_vals, "s--", color=C_PLUM, linewidth=1.6, markersize=5.0, label="Version II: Internal FiLM Gating")
    ax.set_xticks(xr)
    ax.set_xticklabels([l for _, l in reg_m], fontsize=7.2)
    ax.set_ylabel("Oracle Regret vs Ctx×Drug Oracle (×10⁻³ MSE; ↓ better)")
    ax.set_title("(c) Oracle Regret: Version I vs Version II (Clean3 5-Fold)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D5DD")

    # --- (d) Per-Organ Generalization Across All 9 Held-Out Organs (Clean3 5-Fold) ---
    ax = axes[1, 1]
    style_ax(ax, grid_axis="y")
    org_c3 = df_org[(df_org["dataset"] == "tahoe_clean3") & (df_org["tag"].str.contains("unseen_ctx_only"))].copy()
    if len(org_c3) == 0:
        org_c3 = df_org[df_org["dataset"] == "tahoe_clean3"].copy()
    # Average across seeds per organ
    org_agg = org_c3.groupby("organ", as_index=False).mean(numeric_only=True)
    # Sort by ungated MSE descending
    if "mse_ungated_full" in org_agg.columns:
        org_agg = org_agg.sort_values("mse_ungated_full", ascending=False).reset_index(drop=True)
    xo = np.arange(len(org_agg))
    wo = 0.20
    org_series = [
        ("mse_ungated_full", "Ungated", C_GRAY),
        ("mse_val_tuned_best_const", "Val-Const", C_OCHRE),
        ("mse_orig_scgpt_gate_tau25", "Orig scGPT", C_RED),
        ("mse_A4_drug_aware", "OOC A4 Full", C_BLUE),
    ]
    for k, (col_k, lbl, col) in enumerate(org_series):
        if col_k in org_agg.columns:
            ax.bar(xo + (k - 1.5) * wo, org_agg[col_k].to_numpy(), width=wo, color=col, edgecolor="white", linewidth=0.4, label=lbl)
    ax.set_xticks(xo)
    ax.set_xticklabels([str(o).replace("CNS/", "").replace("Esophagus/Stomach", "Esoph/Stom")[:11] for o in org_agg["organ"]], rotation=28, ha="right", fontsize=7.2)
    ax.set_ylim(0.028, 0.068)
    ax.set_ylabel("DE50 MSE (3-Seed Mean)")
    ax.set_title("(d) Per-Organ Generalization (All 9 Held-Out Organs)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D5DD", ncol=2, fontsize=6.8)

    fig.suptitle("Figure 4. Adaptive Reliability Shrinkage under Cross-Organ Context Shift", fontsize=11, fontweight="bold", y=0.98)
    save_multi(fig, FIGS / "figure4_adaptive_shrinkage")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="+", default=["2", "3", "4"])
    args = ap.parse_args()
    set_icml_style()
    if "2" in args.figs:
        plot_figure2()
    if "3" in args.figs:
        plot_figure3()
    if "4" in args.figs:
        plot_figure4()


if __name__ == "__main__":
    main()
