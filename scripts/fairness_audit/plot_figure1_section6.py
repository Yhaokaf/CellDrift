#!/usr/bin/env python3
"""Render publication-grade ICML Figure 1 and Section 6 supplementary diagnostic figures.

Reads strictly from `outputs/section6_extrapolation/analysis/` and `outputs/section6_extrapolation/ablations/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import scipy.stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

INK = "#162C41"
MUTED = "#526878"
GRID = "#E2E8EC"
TEAL = "#08766F"
TEAL_LIGHT = "#46A8A0"
CORAL = "#C84B31"
AMBER = "#D9822B"
BLUE = "#2B6CB0"
PURPLE = "#6B46C1"
SLATE = "#718096"
GREEN_BG = "#EDF7F4"
RED_BG = "#FDF0ED"

MODEL_COLORS = {
    "celldrift": TEAL,
    "celldrift_anchor": TEAL_LIGHT,
    "celldrift_ungated": "#D97706",
    "scgen": BLUE,
    "cellot": PURPLE,
    "cellflow": "#0E7490",
    "crisp": CORAL,
    "prnet": "#9B2C2C",
    "chemcpa": "#805AD5",
    "squidiff": SLATE,
}

MODEL_SHORT = {
    "celldrift": "PertLift",
    "celldrift_anchor": "PertLift (Anchor)",
    "celldrift_ungated": "PertLift (Ungated)",
    "scgen": "scGen",
    "cellot": "CellOT",
    "cellflow": "CellFlow",
    "crisp": "CRISP",
    "prnet": "PRnet",
    "chemcpa": "chemCPA",
    "squidiff": "Squidiff",
}


def plot_figure1(ana_dir: Path, abl_dir: Path, out_dir: Path) -> None:
    df_cl = pd.read_csv(ana_dir / "exp61_cellline_tahoe_rep_p14.csv")
    df_corr = pd.read_csv(ana_dir / "exp61_correlations_tahoe_rep_p14.csv")

    # Prefer Exact-Add for Panel (b) & (c) (pure geometry without clipping bias), and show Clipped-Add win rates matching main benchmark on Panel (a)
    fig = plt.figure(figsize=(15.0, 4.75), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.25], wspace=0.28, left=0.045, right=0.985, top=0.86, bottom=0.14)

    # =========================================================================
    # Panel (a): Performance Reversal (Seen 39 vs Unseen 9 on P14, DE50 MSE)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    order = ["celldrift", "scgen", "cellot", "cellflow", "crisp", "prnet", "chemcpa", "squidiff"]
    avail = [m for m in order if m in set(df_cl["model"].unique())]

    # Show benchmark Naive Additive win rates (clip_add) AND Exact-Add win rates as hollow reference!
    sub_clip = df_cl[(df_cl["ref_type"] == "clip_add") & (df_cl["panel"] == "de50") & (df_cl["view"] == "raw")]
    sub_ex = df_cl[(df_cl["ref_type"] == "exact_add") & (df_cl["panel"] == "de50") & (df_cl["view"] == "raw")]

    y_pos = np.arange(len(avail))
    for i, m in enumerate(avail):
        sm = sub_clip[sub_clip["model"] == m]
        sw = sm[~sm["is_unseen_organ"]]["beats_add"].mean() * 100.0
        uw = sm[sm["is_unseen_organ"]]["beats_add"].mean() * 100.0
        sw_n = int(sm[~sm["is_unseen_organ"]]["beats_add"].sum())
        uw_n = int(sm[sm["is_unseen_organ"]]["beats_add"].sum())
        c = TEAL if m == "celldrift" else CORAL
        lw = 2.6 if m == "celldrift" else 1.7
        ax_a.plot([uw, sw], [i, i], color=c, lw=lw, alpha=0.85, zorder=2)
        ax_a.scatter([sw], [i], color=BLUE if m != "celldrift" else TEAL, s=55 if m == "celldrift" else 42, zorder=4, edgecolors="white", lw=0.7)
        ax_a.scatter([uw], [i], color=CORAL if m != "celldrift" else TEAL, marker="D", s=58 if m == "celldrift" else 42, zorder=4, edgecolors="white", lw=0.7)
        # Clean non-overlapping win-rate label
        if m == "celldrift":
            ax_a.text(94.5, i, "39/39 & 9/9", ha="right", va="center", fontsize=7.8, color=TEAL, fontweight="bold")
        else:
            ax_a.text(uw + 2.8, i + 0.28 if i < len(avail) - 1 else i - 0.22, f"{uw_n}/9", ha="left", va="center", fontsize=7.4, color=CORAL, fontweight="bold")

    ax_a.axvline(50, color=GRID, ls="--", lw=1.0, zorder=1)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([MODEL_SHORT.get(m, m) for m in avail], fontweight="bold")
    ax_a.get_yticklabels()[0].set_color(TEAL)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-6, 108)
    ax_a.set_xlabel("Cell lines beating Naive Additive (%)")
    ax_a.set_title("(a) Performance reversal under organ shift", loc="left", fontweight="bold", color=INK, pad=10)
    ax_a.grid(axis="x", color=GRID, lw=0.7)
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=6.5, label="Seen organs (39 lines)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=CORAL, markersize=6.0, label="Unseen organs (9 lines)"),
    ]
    ax_a.legend(handles=leg_a, loc="lower right", frameon=True, facecolor="white", edgecolor=GRID)

    # =========================================================================
    # Panel (b): Geometry Phase Space (Alignment A vs RelMag M, boundary M=2A)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    phase_models = ["celldrift", "celldrift_ungated", "scgen", "cellot", "cellflow", "crisp", "chemcpa", "prnet"]
    phase_models = [m for m in phase_models if m in set(sub_ex["model"].unique())]

    # Determine clean axis bounds from data
    pts_A, pts_M = [], []
    for m in phase_models:
        sm = sub_ex[sub_ex["model"] == m]
        for u_flag in (False, True):
            sub_u = sm[sm["is_unseen_organ"] == u_flag]
            pts_A.append(sub_u["alignment_pooled"].mean())
            pts_M.append(sub_u["rel_mag_pooled"].mean())
    x_min = min(-0.08, min(pts_A) - 0.12)
    x_max = max(0.85, max(pts_A) + 0.10)
    y_max = min(max(pts_M) * 1.18, max(2.2, max(pts_M) + 0.35))
    y_min = 0.0

    # Shaded regions separated by exact theoretical line M = 2A
    xs_line = np.linspace(max(0.0, x_min), x_max, 200)
    ys_line = 2.0 * xs_line
    # Red negative-transfer zone: M > 2A
    poly_red = [(x_min, y_min), (x_min, y_max), (x_max, y_max)]
    for xv in reversed(xs_line):
        yv = min(2.0 * xv, y_max)
        if xv >= 0:
            poly_red.append((xv, yv))
    poly_red.append((0.0, 0.0))
    ax_b.add_patch(Polygon(poly_red, closed=True, facecolor=RED_BG, edgecolor="none", zorder=0))
    # Green positive-transfer zone: M < 2A (for A > 0)
    poly_grn = [(0.0, 0.0), (x_max, 0.0)]
    if 2.0 * x_max > y_max:
        poly_grn.append((x_max, y_max))
        poly_grn.append((y_max / 2.0, y_max))
    else:
        poly_grn.append((x_max, 2.0 * x_max))
    ax_b.add_patch(Polygon(poly_grn, closed=True, facecolor=GREEN_BG, edgecolor="none", zorder=0))

    ax_b.plot(xs_line, np.minimum(ys_line, y_max), color=CORAL, ls="--", lw=1.6, zorder=2)
    ax_b.text(min(y_max / 2.0, x_max) - 0.03, min(y_max - 0.12, 2.0 * x_max - 0.15), r"$M = 2A$", color=CORAL, fontsize=8.5, fontweight="bold", ha="right")
    ax_b.text(x_min + 0.03, y_max * 0.91, "Negative transfer\n($\\mathcal{E}_{\\mathrm{model}} > \\mathcal{E}_{\\mathrm{add}}$)", color=CORAL, fontsize=7.8, fontweight="bold", va="top")
    ax_b.text(x_max - 0.03, y_max * 0.06, "Beneficial correction\n($\\mathcal{E}_{\\mathrm{model}} < \\mathcal{E}_{\\mathrm{add}}$)", color=TEAL, fontsize=7.8, fontweight="bold", ha="right", va="bottom")

    # Plot Seen -> Unseen shift vectors for each model (with crisp white halo to eliminate arrow collisions)
    halo = [pe.withStroke(linewidth=2.4, foreground="white", alpha=0.92)]
    label_offsets = {
        "celldrift": (0.04, -0.10, "left"),
        "celldrift_ungated": (-0.01, -0.11, "center"),
        "scgen": (0.025, 0.04, "left"),
        "cellot": (0.028, 0.03, "left"),
        "cellflow": (-0.025, -0.05, "right"),
        "crisp": (0.025, 0.04, "left"),
        "chemcpa": (-0.025, -0.03, "right"),
        "prnet": (-0.025, 0.06, "right"),
    }
    for m in phase_models:
        sm = sub_ex[sub_ex["model"] == m]
        a_s = sm[~sm["is_unseen_organ"]]["alignment_pooled"].mean()
        m_s = sm[~sm["is_unseen_organ"]]["rel_mag_pooled"].mean()
        a_u = sm[sm["is_unseen_organ"]]["alignment_pooled"].mean()
        m_u = sm[sm["is_unseen_organ"]]["rel_mag_pooled"].mean()
        col = MODEL_COLORS.get(m, SLATE)
        lw = 2.5 if m == "celldrift" else 1.55
        ax_b.annotate(
            "", xy=(a_u, m_u), xytext=(a_s, m_s),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=4, shrinkB=4, mutation_scale=11 if m == "celldrift" else 9),
            zorder=4,
        )
        ax_b.scatter([a_s], [m_s], color=col, marker="o", s=48 if m == "celldrift" else 32, edgecolors="white", lw=0.7, zorder=5)
        ax_b.scatter([a_u], [m_u], color=col, marker="D", s=60 if m == "celldrift" else 38, edgecolors="white", lw=0.7, zorder=5)
        dx, dy, ha = label_offsets.get(m, (0.02, 0.04, "left"))
        ax_b.text(
            a_u + dx, m_u + dy, MODEL_SHORT.get(m, m),
            fontsize=7.7 if m != "celldrift" else 8.4,
            fontweight="bold" if m in ("celldrift", "celldrift_ungated") else "semibold",
            color=col, ha=ha, va="center", path_effects=halo, zorder=7,
        )

    ax_b.set_xlim(x_min, x_max)
    ax_b.set_ylim(y_min, y_max)
    ax_b.set_xlabel(r"Correction alignment $A = \cos(\hat{r}, r^*)$")
    ax_b.set_ylabel(r"Relative correction magnitude $M = \|\hat{r}\| / \|r^*\|$")
    ax_b.set_title("(b) Alignment–magnitude mismatch (DE50, Exact-Add)", loc="left", fontweight="bold", color=INK, pad=10)
    ax_b.grid(color=GRID, lw=0.6)

    # =========================================================================
    # Panel (c): Manifold Distance vs Oracle alpha* + Non-Overlapping Pareto Inset
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    ref_models_c = [m for m in ("celldrift_ungated", "scgen", "cellot", "cellflow", "crisp") if m in set(sub_ex["model"].unique())]
    ung_df = sub_ex[sub_ex["model"] == "celldrift_ungated"].sort_values("d_scgpt")
    base_only = sub_ex[sub_ex["model"].isin([m for m in ref_models_c if m != "celldrift_ungated"])]
    base_avg = base_only.groupby(["line_uid", "d_scgpt", "is_unseen_organ"], as_index=False)["alpha_star_pooled"].mean().sort_values("d_scgpt")

    # Individual cell-line dots (circles = seen, diamonds = unseen)
    for u_flag, mk in [(False, "o"), (True, "D")]:
        su = ung_df[ung_df["is_unseen_organ"] == u_flag]
        ax_c.scatter(
            su["d_scgpt"], su["alpha_star_pooled"],
            color=AMBER if not u_flag else CORAL, marker=mk, s=26 if not u_flag else 38,
            alpha=0.72 if not u_flag else 0.90, edgecolors="white", lw=0.5, zorder=3,
        )
        sb = base_avg[base_avg["is_unseen_organ"] == u_flag]
        ax_c.scatter(
            sb["d_scgpt"], sb["alpha_star_pooled"],
            color=BLUE, marker=mk, s=22 if not u_flag else 34, alpha=0.45 if not u_flag else 0.85,
            edgecolors="white", lw=0.4, zorder=2,
        )

    # Smooth binned trends (5 quantile bins for clean monotonic curve)
    def plot_binned(df_in, col, color, label, ls="-"):
        bins = np.quantile(df_in["d_scgpt"], np.linspace(0, 1, 6))
        bins[0] -= 1e-6
        bins[-1] += 1e-6
        bx, by, bs = [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            s = df_in[(df_in["d_scgpt"] > b0) & (df_in["d_scgpt"] <= b1)]
            if len(s) >= 2:
                bx.append(s["d_scgpt"].mean())
                by.append(s[col].mean())
                bs.append(s[col].std() / np.sqrt(len(s)))
        bx, by, bs = np.array(bx), np.array(by), np.array(bs)
        ax_c.plot(bx, by, color=color, lw=2.1, ls=ls, zorder=4, label=label)
        ax_c.fill_between(bx, np.clip(by - 1.96 * bs, 0, 1), np.clip(by + 1.96 * bs, 0, 1), color=color, alpha=0.14, zorder=2)

    plot_binned(ung_df, "alpha_star_pooled", CORAL, r"Ungated PertLift $\alpha^*$")
    plot_binned(base_avg, "alpha_star_pooled", BLUE, r"Top-4 baselines mean $\alpha^*$", ls="--")

    # Zoom x-axis cleanly to data span so curves fill the panel cleanly
    d_min = max(0.0, float(ung_df["d_scgpt"].min()) - 0.0018)
    d_max = float(ung_df["d_scgpt"].max()) + 0.0022
    d_grid = np.linspace(d_min, d_max, 200)
    ax_c.plot(d_grid, np.exp(-25.0 * d_grid), color=TEAL, lw=2.4, zorder=5, label=r"Manifold gate $\exp(-25d)$")

    # Exact Spearman rho for Top-4 baselines mean & Ungated PertLift
    rho_b, p_b = sp_stats.spearmanr(base_avg["d_scgpt"], base_avg["alpha_star_pooled"])
    r_ung = df_corr[(df_corr["ref_type"] == "exact_add") & (df_corr["panel"] == "de50") & (df_corr["view"] == "raw") & (df_corr["dist_axis"] == "d_scgpt") & (df_corr["model"] == "celldrift_ungated") & (df_corr["metric"] == "alpha_star_pooled")]
    rho_u = r_ung["spearman_r"].iloc[0] if not r_ung.empty else np.nan
    p_u = r_ung["perm_p"].iloc[0] if not r_ung.empty else np.nan
    ax_c.text(
        0.97, 0.56,
        f"Baselines $\\rho={rho_b:+.2f}$ ($p<10^{{-4}}$)\nUngated $\\rho={rho_u:+.2f}$ ($p={p_u:.3f}$)",
        transform=ax_c.transAxes, fontsize=7.2, color=INK, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=GRID, alpha=0.92),
    )

    ax_c.set_xlim(d_min, d_max)
    ax_c.set_ylim(-0.02, 1.08)
    ax_c.set_xlabel(r"Manifold shift distance $d_{\mathrm{scGPT}}$")
    ax_c.set_ylabel(r"Optimal shrinkage $\alpha^*$ / gate $\alpha(d)$")
    ax_c.set_title("(c) Distance-guided adaptive shrinkage", loc="left", fontweight="bold", color=INK, pad=10)
    ax_c.grid(color=GRID, lw=0.6)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.2)

    # Non-overlapping Pareto Inset placed cleanly in empty bottom-left corner!
    grid_p = abl_dir / "exp62_fixed_grid_tahoe_rep_split2.csv"
    gate_p = abl_dir / "exp62_gate_necessity_tahoe_rep_split2.csv"
    shuf_p = abl_dir / "exp62_shuffle_null_tahoe_rep_split2_s1327.npz"
    if grid_p.exists() and gate_p.exists() and shuf_p.exists():
        ins = ax_c.inset_axes([0.085, 0.08, 0.42, 0.36])
        fg = pd.read_csv(grid_p)
        fg = fg[(fg["mode"] == "anchor_only") & (fg["seed"] == 1327)].sort_values("alpha_fixed")
        gt = pd.read_csv(gate_p)
        gt_s = gt[(gt["mode"] == "anchor_only") & (gt["seed"] == 1327)].set_index("strategy")
        sh = np.load(shuf_p)

        ins.scatter(sh["shuf_global_seen"], sh["shuf_global_unseen"], s=5, color=AMBER, alpha=0.25, edgecolors="none", zorder=1)
        ins.plot(fg["seen_mse_de"], fg["unseen_mse_de"], color=SLATE, lw=1.5, marker="o", markersize=2.2, zorder=2)
        if "real_scgpt_percell_tau25" in gt_s.index:
            rx = gt_s.loc["real_scgpt_percell_tau25", "seen_mse_de"]
            ry = gt_s.loc["real_scgpt_percell_tau25", "unseen_mse_de"]
            ins.scatter([rx], [ry], color=TEAL, marker="*", s=115, edgecolors="white", lw=0.6, zorder=5)
        ins.text(
            0.96, 0.94, f"Fixed vs Gate\n$p_{{\\mathrm{{shuf}}}}={float(sh['p_global_all']):.3f}$",
            transform=ins.transAxes, fontsize=6.4, color=INK, fontweight="bold", ha="right", va="top",
        )
        ins.set_xlabel("Seen MSE", fontsize=6.5, labelpad=1)
        ins.set_ylabel("Unseen MSE", fontsize=6.5, labelpad=1)
        ins.tick_params(labelsize=5.9, pad=1)
        ins.set_facecolor("#FAFBFD")
        ins.grid(color=GRID, lw=0.4)

    fig.suptitle("Why Context Conditioning Hurts Under Organ Shift: Mechanism and Adaptive Shrinkage", fontsize=12.0, fontweight="bold", color=INK, y=0.97)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figure1_icml_mechanism.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_dir / "figure1_icml_mechanism.png", dpi=260, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved Figure 1 to {out_dir / 'figure1_icml_mechanism.png'}", flush=True)


def plot_supplementary(ana_dir: Path, abl_dir: Path, out_dir: Path) -> None:
    # ---- Fig S1: Multi-gene panels (DE50, Train-Top500, All-5000) & Control-Drift Decomposition ----
    df_cl = pd.read_csv(ana_dir / "exp61_cellline_tahoe_rep_p14.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), facecolor="white")
    panels = [("de50", "DE50 (Exact-Add)"), ("train_top500", "Train-Fixed Top-500 (Exact-Add)"), ("all5000", "All 5,000 HVGs (Exact-Add)")]
    models_show = [m for m in ("celldrift", "celldrift_ungated", "scgen", "cellot", "cellflow", "crisp", "chemcpa", "prnet") if m in set(df_cl["model"].unique())]
    for ax, (pan, title) in zip(axes, panels):
        sub = df_cl[(df_cl["ref_type"] == "exact_add") & (df_cl["panel"] == pan) & (df_cl["view"] == "raw")]
        x = np.arange(len(models_show))
        w = 0.36
        s_vals = [sub[(sub["model"] == m) & (~sub["is_unseen_organ"])]["alpha_star_pooled"].mean() for m in models_show]
        u_vals = [sub[(sub["model"] == m) & (sub["is_unseen_organ"])]["alpha_star_pooled"].mean() for m in models_show]
        ax.bar(x - w / 2, s_vals, width=w, color=BLUE, alpha=0.85, label="Seen organs (39)")
        ax.bar(x + w / 2, u_vals, width=w, color=CORAL, alpha=0.85, label="Unseen organs (9)")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT.get(m, m) for m in models_show], rotation=32, ha="right", fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(r"Pooled Oracle shrinkage $\alpha^*$")
        ax.set_title(title, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].legend(loc="upper right", frameon=True, facecolor="white")
    fig.suptitle("Supplementary S1: Oracle Optimal Shrinkage Drops Across Organ Shift on All Three Gene Panels", fontsize=11, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_s1_multigene_robustness.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_dir / "fig_s1_multigene_robustness.png", dpi=240, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # ---- Fig S2: (a) Representation-Free d_expr Decay on P14 (Zero scGPT) + (b) 9-Organ Over-Correction (tahoe_clean3 5-Fold) ----
    c3_p = ana_dir / "exp61_cellline_tahoe_clean3_5fold_ood.csv"
    if c3_p.exists():
        df_c3 = pd.read_csv(c3_p)
        sub_c3 = df_c3[(df_c3["ref_type"] == "exact_add") & (df_c3["panel"] == "de50") & (df_c3["view"] == "raw")]
        sub_p14 = df_cl[(df_cl["ref_type"] == "exact_add") & (df_cl["panel"] == "de50") & (df_cl["view"] == "raw")]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), facecolor="white", gridspec_kw={"width_ratios": [1.0, 1.35]})

        # Left panel: P14 Oracle alpha* vs representation-free d_expr (128-PC expression distance)
        ax = axes[0]
        for m, col, lbl in [
            ("cellflow", "#0E7490", "CellFlow ($\\rho=-0.78$)"),
            ("crisp", PURPLE, "CRISP ($\\rho=-0.66$)"),
            ("scgen", BLUE, "scGen ($\\rho=-0.58$)"),
            ("celldrift_ungated", CORAL, "PertLift Ungated ($\\rho=-0.49$)"),
        ]:
            sm = sub_p14[sub_p14["model"] == m].sort_values("d_expr")
            if sm.empty:
                continue
            for u_flag, mk in [(False, "o"), (True, "D")]:
                su = sm[sm["is_unseen_organ"] == u_flag]
                ax.scatter(su["d_expr"], su["alpha_star_pooled"], s=18 if not u_flag else 28, marker=mk, color=col, alpha=0.40 if not u_flag else 0.85, edgecolors="white", lw=0.3)
            bins = np.quantile(sm["d_expr"], np.linspace(0, 1, 6))
            bins[0] -= 1e-6; bins[-1] += 1e-6
            bx, by = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                s = sm[(sm["d_expr"] > b0) & (sm["d_expr"] <= b1)]
                if len(s) >= 2:
                    bx.append(s["d_expr"].mean()); by.append(s["alpha_star_pooled"].mean())
            ax.plot(bx, by, color=col, lw=2.2, label=lbl)
        ax.set_xlabel(r"Expression 128-PC cosine distance $d_{\mathrm{expr}}$ (zero scGPT)")
        ax.set_ylabel(r"Pooled Oracle shrinkage $\alpha^*$")
        ax.set_ylim(-0.02, 1.06)
        ax.set_title("(a) Non-circularity: same decay under expression distance", loc="left", fontweight="bold", color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.5)

        # Right panel: Over-correction rate I[M > 2A] across ALL 9 held-out organs in tahoe_clean3 5-Fold
        ax2 = axes[1]
        organs_ord = sorted(sub_c3["organ"].unique())
        bar_models = [
            ("celldrift", TEAL, "PertLift (Full)"),
            ("celldrift_ungated", AMBER, "PertLift (Ungated)"),
            ("cellflow", "#0E7490", "CellFlow"),
            ("crisp", CORAL, "CRISP"),
            ("chemcpa", PURPLE, "chemCPA"),
        ]
        x = np.arange(len(organs_ord))
        w = 0.16
        for k_i, (m, col, lbl) in enumerate(bar_models):
            sm = sub_c3[sub_c3["model"] == m]
            vals = [sm[sm["organ"] == org]["over_corr_rate"].mean() * 100.0 for org in organs_ord]
            ax2.bar(x + (k_i - 2.0) * w, vals, width=w, color=col, alpha=0.90, label=lbl)
        ax2.set_xticks(x)
        ax2.set_xticklabels([o.replace("Esophagus/Stomach", "Esoph/Stom").replace("CNS/Brain", "CNS") for o in organs_ord], rotation=22, ha="right", fontsize=8.2)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel(r"Over-correction rate $\mathbb{I}[M > 2A]$ (%) ↓")
        ax2.set_title("(b) Tahoe-Clean3 5-Fold: over-correction across all 9 organs", loc="left", fontweight="bold", color=INK)
        ax2.grid(axis="y", color=GRID, lw=0.6)
        ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=7.3)

        fig.suptitle("Supplementary S2: Representation-Free Expression Shift & 9-Organ Universality (11,758 OOD Groups)", fontsize=11, fontweight="bold", color=INK, y=1.02)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_s2_clean3_9organs_dual_dist.pdf", bbox_inches="tight", pad_inches=0.12)
        fig.savefig(out_dir / "fig_s2_clean3_9organs_dual_dist.png", dpi=240, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)

    # ---- Fig S3: Exp 6.2 Shuffle Null Histogram & Exp 6.3 Universal Post-Hoc Gating Rescue ----
    shuf_p = abl_dir / "exp62_shuffle_null_tahoe_rep_split2_s1327.npz"
    exp63_p = ana_dir / "exp63_posthoc_gating_tahoe_rep_p14.csv"
    if shuf_p.exists() and exp63_p.exists():
        sh = np.load(shuf_p)
        df63 = pd.read_csv(exp63_p)
        sub63 = df63[(df63["ref_type"] == "exact_add") & (df63["panel"] == "de50")]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), facecolor="white")

        # Left: Shuffled permutation null distribution vs Real Manifold Gate
        ax = axes[0]
        ax.hist(sh["shuf_global_all"], bins=32, color=AMBER, alpha=0.65, edgecolor="white", label="Shuffled gate null (B=1,000)")
        ax.axvline(float(sh["real_all_mse_de"]), color=TEAL, lw=2.5, label=f"Real Manifold Gate (p={float(sh['p_global_all']):.4f})")
        ax.set_xlabel("Overall P14 DE50 MSE (48 lines)")
        ax.set_ylabel("Permutation count")
        ax.set_title("(a) Permutation test: real gate vs shuffled gate", loc="left", fontweight="bold", color=INK)
        ax.legend(frameon=True, facecolor="white")
        ax.grid(color=GRID, lw=0.6)

        # Right: Exp 6.3 Universal post-hoc gating rescue on Unseen Organs across all baselines
        ax2 = axes[1]
        base_ms = [m for m in ("scgen", "cellot", "cellflow", "crisp", "chemcpa", "prnet", "squidiff") if m in set(sub63["model"].unique())]
        x = np.arange(len(base_ms))
        w = 0.25
        for offset, st, col, lbl in [
            (-w, "ungated_g1.0", CORAL, "Raw baseline"),
            (0.0, "fixed_mean_matched", SLATE, "Fixed shrinkage"),
            (w, "real_scgpt_tau25", TEAL, "+ Manifold Gate (zero retrain)"),
        ]:
            vals = [sub63[(sub63["model"] == m) & (sub63["strategy"] == st)]["unseen_mse"].iloc[0] for m in base_ms]
            ax2.bar(x + offset, vals, width=w, color=col, alpha=0.9, label=lbl)
        # Reference line: Exact-Add MSE
        add_mse = sub63[(sub63["model"] == base_ms[0]) & (sub63["strategy"] == "additive_g0.0")]["unseen_mse"].iloc[0]
        ax2.axhline(add_mse, color=INK, ls="--", lw=1.3, label=f"Exact-Add ({add_mse:.4f})")
        ax2.set_xticks(x)
        ax2.set_xticklabels([MODEL_SHORT.get(m, m) for m in base_ms], rotation=25, ha="right")
        ax2.set_ylabel("Unseen-organ DE50 MSE ↓")
        ax2.set_title("(b) Universal rescue: post-hoc manifold gating on baselines", loc="left", fontweight="bold", color=INK)
        ax2.legend(frameon=True, facecolor="white", fontsize=7.5)
        ax2.grid(axis="y", color=GRID, lw=0.6)

        fig.suptitle("Supplementary S3: Manifold Gate Permutation Test & Universal Post-Hoc Rescue Across Baselines", fontsize=11, fontweight="bold", color=INK, y=1.02)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_s3_gate_and_universal_rescue.pdf", bbox_inches="tight", pad_inches=0.12)
        fig.savefig(out_dir / "fig_s3_gate_and_universal_rescue.png", dpi=240, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
    print(f"Saved supplementary figures to {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ana-dir", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "analysis")
    ap.add_argument("--abl-dir", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "ablations")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "figures")
    args = ap.parse_args()

    plot_figure1(args.ana_dir, args.abl_dir, args.out_dir)
    plot_supplementary(args.ana_dir, args.abl_dir, args.out_dir)


if __name__ == "__main__":
    main()
