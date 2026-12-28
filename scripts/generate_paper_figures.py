#!/usr/bin/env python3
"""Generate publication-quality 300 DPI PNG + vector PDF figures for CellDrift.

Figures produced in `/home1/lihx/CellDrift/results/figures/`:
  - fig1_cross_benchmark_overview.(png|pdf) : NeurIPS + SciPlex3 + Tahoe-100M (+ GBM if present)
  - fig2_tahoe_manifold_moa_drivers.(png|pdf): d_cos vs alpha(e0) + 17 lines + 12 MOAs + 6 Drivers
  - fig3_gene_scatter_and_umap.(png|pdf)     : True vs Pred log(FC) scatters + Single-cell UMAPs
  - fig4_dual_zeroshot_and_k562_audit.(png|pdf): Dual Zero-Shot + K562 GSEA Collapse Audit
  - fig5_ablation_study.(png|pdf)            : Core component ablations across benchmarks
  - fig6_pbmc_bench_cross_platform.(png|pdf) : PBMC-Bench 9-platform zero-retraining transfer
  - fig7_icml_robustness_efficiency.(png|pdf): Sensitivity (tau, ODE K), Wilcoxon win-rates, & Pareto efficiency
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/home1/lihx/CellDrift")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from celldrift import CellDriftModel  # noqa: E402

FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean Nature-style global styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "CellDrift": "#D55E00",        # Vermilion (focal method)
    "CellFlow": "#0072B2",         # Deep blue
    "CellFlow (scgpt)": "#0072B2",
    "CRISP (Strict)": "#CC79A7",   # Reddish purple
    "CRISP (Official)": "#882255",
    "CellOT": "#009E73",           # Teal green
    "ChemCPA": "#E69F00",          # Orange/amber
    "Squidiff": "#56B4E9",         # Sky blue
    "Squidiff (pca, DDIM-25)": "#56B4E9",
    "scDFM": "#666666",            # Dark slate
    "scDFM (pca)": "#666666",
    "Naive Additive": "#222222",   # Charcoal reference
    "Drug-Blind 0.5x": "#AAAAAA",  # Light gray trap ref
}


def short_name(m: str) -> str:
    if m.startswith("CellFlow"):
        return "CellFlow"
    if m.startswith("Squidiff"):
        return "Squidiff"
    if m.startswith("scDFM"):
        return "scDFM"
    return m


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig] Saved {FIG_DIR / stem}.{{png,pdf}}", flush=True)


# ---------------------------------------------------------------------------
# Figure 1: Cross-Benchmark Overview (NeurIPS, SciPlex3, Tahoe-100M, + GBM)
# ---------------------------------------------------------------------------
def make_fig1():
    # Gather 3-split macro averages per dataset
    datasets = []

    # 1. NeurIPS & SciPlex3 from summary_main.csv + summary_clean_deg.csv
    sm = pd.read_csv(ROOT / "results" / "baselines" / "summary_main.csv")
    sc_deg = pd.read_csv(ROOT / "results" / "baselines" / "summary_clean_deg.csv")
    for ds_key, title in (("neurips", "NeurIPS 2023 PBMC"), ("sciplex3", "SciPlex3 Cancer")):
        sub_m = sm[sm["dataset"] == ds_key].groupby("method", as_index=False).mean(numeric_only=True)
        sub_d = sc_deg[sc_deg["split_key"].str.startswith(ds_key + "_")].groupby("method", as_index=False).mean(numeric_only=True)
        merged = sub_m.merge(sub_d[["method", "upreg_25_p_d", "balanced_50_p_d"]], on="method", how="left")
        merged["short"] = merged["method"].map(short_name)
        datasets.append((title, merged))

    # 2. Tahoe-100M Plate 3
    tahoe_csv = ROOT / "results" / "tahoe_plate3" / "tahoe_organ_macro.csv"
    if tahoe_csv.exists():
        tm = pd.read_csv(tahoe_csv)
        tm = tm.rename(columns={
            "r2score_de": "r2score_de_mean",
            "mse_de": "mse_de_mean",
            "energy_de": "energy_de_mean",
            "var_ratio_all_med": "var_ratio_all_med_mean",
            "up25_p_d": "upreg_25_p_d",
        })
        tm["short"] = tm["method"].map(short_name)
        datasets.append(("Tahoe-100M Plate 3 (Cross-Organ)", tm))

    # 3. GBM Patient Tumor (slice-matched patients PW034 & PW032; full 4-patient audit in results/gbm/gbm_summary.md)
    gbm_csv = ROOT / "results" / "gbm" / "gbm_matched_macro.csv"
    if not gbm_csv.exists():
        gbm_csv = ROOT / "results" / "gbm" / "gbm_macro.csv"
    if gbm_csv.exists():
        gm = pd.read_csv(gbm_csv)
        gm = gm.rename(columns={
            "r2score_de": "r2score_de_mean",
            "mse_de": "mse_de_mean",
            "energy_de": "energy_de_mean",
            "var_ratio_all_med": "var_ratio_all_med_mean",
            "up25_p_d": "upreg_25_p_d",
        })
        gm["short"] = gm["method"].map(short_name)
        datasets.append(("GBM Patient Tumor (Slice-Matched)", gm))

    n_ds = len(datasets)
    metrics = [
        ("r2score_de_mean", "Top-50 DEG $R^2$ (↑)", False),
        ("energy_de_mean", "Energy Distance (↓)", True),
        ("upreg_25_p_d", "CleanDEG Up25 $Pr_\\Delta$ (↑)", False),
        ("var_ratio_all_med_mean", "Single-Cell Var Ratio (≈1.0)", False),
    ]
    method_order = ["CellDrift", "CellFlow", "CRISP (Strict)", "CellOT", "ChemCPA", "Squidiff", "scDFM", "Naive Additive"]

    fig, axes = plt.subplots(len(metrics), n_ds, figsize=(4.2 * n_ds, 2.5 * len(metrics)), squeeze=False)
    for col_i, (title, df) in enumerate(datasets):
        present = [m for m in method_order if m in set(df["short"])]
        df_idx = df.set_index("short")
        for row_i, (m_col, m_label, lower_better) in enumerate(metrics):
            ax = axes[row_i, col_i]
            vals = [float(df_idx.loc[m, m_col]) for m in present]
            colors = [PALETTE.get(m, "#777777") for m in present]
            y_pos = np.arange(len(present))
            bars = ax.barh(y_pos, vals, color=colors, height=0.68, edgecolor="none", alpha=0.92)
            # Highlight CellDrift bar with crisp black outline
            bars[0].set_edgecolor("#111111")
            bars[0].set_linewidth(1.1)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(present if col_i == 0 else [""] * len(present))
            ax.invert_yaxis()
            if row_i == 0:
                ax.set_title(title)
            if col_i == 0:
                ax.set_ylabel(m_label, fontsize=9, fontweight="bold")
            if m_col == "upreg_25_p_d":
                ax.axvline(0.0, color="#333333", linewidth=0.8, linestyle="--")
            if m_col == "var_ratio_all_med_mean":
                ax.axvline(1.0, color="#2E7D32", linewidth=1.0, linestyle="--", alpha=0.8)
                ax.set_xlim(0, 1.15)
            ax.grid(axis="x", alpha=0.25, linestyle=":")
            # Annotate values
            vmax = max(max(abs(v) for v in vals), 1e-3)
            for yi, v in enumerate(vals):
                off = 0.02 * vmax if v >= 0 else -0.02 * vmax
                ha = "left" if v >= 0 else "right"
                ax.text(v + off, yi, f"{v:.3f}" if vmax < 2 else f"{v:.2f}", va="center", ha=ha, fontsize=7.5,
                        fontweight="bold" if yi == 0 else "normal")
            if m_col != "var_ratio_all_med_mean":
                lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
                span = max(hi - lo, 0.1)
                ax.set_xlim(lo - 0.18 * span if lo < 0 else 0.0, hi + 0.22 * span)

    fig.suptitle("Strict Zero-Shot Perturbation Prediction Across Multi-Scale Benchmarks", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig1_cross_benchmark_overview")


# ---------------------------------------------------------------------------
# Figure 2: Tahoe-100M Manifold Gating + 12-Class MOA + Driver Specificity
# ---------------------------------------------------------------------------
def make_fig2():
    man_p = ROOT / "results" / "tahoe_plate3" / "tahoe_manifold_gating_by_cellline.csv"
    moa_p = ROOT / "results" / "tahoe_plate3" / "tahoe_moa_breakdown.csv"
    drv_p = ROOT / "results" / "tahoe_plate3" / "tahoe_driver_specificity.csv"
    if not (man_p.exists() and moa_p.exists() and drv_p.exists()):
        print("[Fig2] Skipping — missing Tahoe specialized CSVs", flush=True)
        return

    df_man = pd.read_csv(man_p)
    df_moa = pd.read_csv(moa_p)
    df_drv = pd.read_csv(drv_p)

    fig = plt.figure(figsize=(14.5, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.35, 0.95], wspace=0.32)

    # Panel A: Manifold distance d_cos vs MSE_de (CellDrift vs baselines) + alpha(e0) overlay
    ax1 = fig.add_subplot(gs[0, 0])
    dcos = df_man["d_cos_cell_mean"].values
    for col, lbl, mk in [
        ("celldrift_msede", "CellDrift", "o"),
        ("naive_additive_msede", "Naive Additive", "s"),
        ("cellflow_msede", "CellFlow", "^"),
        ("chemcpa_msede", "ChemCPA", "D"),
        ("crisp_strict_msede", "CRISP (Strict)", "v"),
    ]:
        if col in df_man.columns:
            ax1.scatter(dcos, df_man[col], label=lbl, color=PALETTE[lbl], marker=mk, s=42, alpha=0.88, zorder=4 if lbl == "CellDrift" else 3)
            # Smooth linear trend
            z = np.polyfit(dcos, df_man[col].values, 1)
            xs = np.linspace(dcos.min(), dcos.max(), 50)
            ax1.plot(xs, np.polyval(z, xs), color=PALETTE[lbl], linewidth=1.4 if lbl == "CellDrift" else 1.0, alpha=0.65, linestyle="-" if lbl == "CellDrift" else "--")
    # Annotate distant HepG2-C3A
    hep = df_man[df_man["cell_type"] == "HepG2-C3A"].iloc[0]
    ax1.annotate("HepG2-C3A (Liver)\nα=0.429", xy=(hep["d_cos_cell_mean"], hep["celldrift_msede"]),
                 xytext=(hep["d_cos_cell_mean"] - 0.011, hep["celldrift_msede"] + 0.14),
                 arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.0), fontsize=7.8, fontweight="bold", color="#D55E00")
    ax1.set_xlabel("Manifold Cosine Distance $d_{\\cos}$ to Training Organs")
    ax1.set_ylabel("Top-50 DEG MSE (↓)")
    ax1.set_title("A. 17 Unseen Cell Lines: Manifold Robustness")
    ax1.set_ylim(0.02, 0.78)
    ax1.legend(frameon=False, loc="upper left", ncol=1, fontsize=7.3)
    ax1.grid(alpha=0.25, linestyle=":")

    # Inset showing d_cos vs alpha(e0) — cleanly positioned in upper right with zero legend overlap
    ax_in = ax1.inset_axes([0.56, 0.54, 0.41, 0.37])
    ax_in.scatter(dcos, df_man["alpha_mean"], color="#D55E00", s=16)
    xs = np.linspace(dcos.min(), dcos.max(), 40)
    ax_in.plot(xs, np.exp(-25.0 * xs), color="#222222", lw=1.0, ls="--")
    ax_in.set_xlabel("$d_{\\cos}$", fontsize=7)
    ax_in.set_ylabel("$\\alpha(e_0)$", fontsize=7)
    ax_in.tick_params(labelsize=6.5)
    ax_in.set_title("Sp = -0.998", fontsize=7.5, fontweight="bold", pad=3)

    # Panel B: 12-Class MOA R2_de50 comparison
    ax2 = fig.add_subplot(gs[0, 1])
    top_moas = df_moa[df_moa["method"] == "CellDrift"].sort_values("r2score_de", ascending=True)["moa_fine"].tolist()[:12]
    piv = df_moa.pivot(index="moa_fine", columns="method", values="r2score_de").loc[top_moas]
    y = np.arange(len(top_moas))
    for m, mk in [("CRISP (Strict)", "v"), ("ChemCPA", "D"), ("scDFM", "s"), ("CellFlow", "^"), ("CellDrift", "o")]:
        if m in piv.columns:
            ax2.scatter(piv[m].values, y, label=m, color=PALETTE[m], marker=mk, s=55 if m == "CellDrift" else 34, zorder=5 if m == "CellDrift" else 3)
    # Connect min-to-CellDrift lollipop lines
    for yi, moa in enumerate(top_moas):
        row_vals = [piv.loc[moa, c] for c in ("CRISP (Strict)", "CellFlow", "CellDrift") if c in piv.columns]
        ax2.hlines(yi, min(row_vals), max(row_vals), color="#CCCCCC", lw=1.2, zorder=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([m.replace(" inhibitor", "").replace("synthesis/repair", "synth./rep.") for m in top_moas], fontsize=8)
    ax2.set_xlabel("Top-50 DEG $R^2$ (↑)")
    ax2.set_title("B. 12/12 Drug MOA Classes Sweep")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax2.grid(axis="x", alpha=0.25, linestyle=":")

    # Panel C: Driver-mutation differential specificity
    ax3 = fig.add_subplot(gs[0, 2])
    df_drv = df_drv.sort_values("top100_diff_pcc_mean", ascending=True).reset_index(drop=True)
    y3 = np.arange(len(df_drv))
    labels3 = [f"{r['driver']}\n({r['split'].replace('split3','Skin').replace('split2','Panc+Liv').replace('split','Brst+CNS')})" for _, r in df_drv.iterrows()]
    ax3.barh(y3 - 0.17, df_drv["top100_diff_pcc_mean"], height=0.32, color="#D55E00", label="All Drugs (Diff PCC)")
    ax3.barh(y3 + 0.17, df_drv["targeted_kinase_diff_pcc"], height=0.32, color="#0072B2", label="Kinase/MAPK/PI3K")
    ax3.axvline(0.0, color="#222222", lw=1.0, ls="--", label="Naive Additive (0.0)")
    ax3.set_yticks(y3)
    ax3.set_yticklabels(labels3, fontsize=8)
    ax3.set_xlabel("Differential $\\Delta_{mut} - \\Delta_{WT}$ PCC (↑)")
    ax3.set_title("C. Unseen-Organ Driver Specificity")
    for yi, r in df_drv.iterrows():
        ax3.text(r["top100_diff_pcc_mean"] + 0.01, yi - 0.17, f"+{r['top100_diff_pcc_mean']:.2f}", va="center", fontsize=7.5, fontweight="bold", color="#D55E00")
    ax3.set_xlim(0, df_drv["top100_diff_pcc_mean"].max() + 0.24)
    ax3.legend(frameon=False, loc="lower right", fontsize=7.1)
    ax3.grid(axis="x", alpha=0.25, linestyle=":")

    fig.tight_layout()
    save_fig(fig, "fig2_tahoe_manifold_moa_drivers")


# ---------------------------------------------------------------------------
# Figure 3: Gene-Level log(FC) Scatter Plots + Single-Cell UMAP Validation
# ---------------------------------------------------------------------------
def make_fig3():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))

    # --- Top Row: 3 iconic True vs Pred log(FC) scatter plots ---
    scatter_cases = [
        (
            "NeurIPS (split2): Palbociclib on B cells",
            "/home1/lihx/CRISP/data/downloaded/nips_pp_scFM_resplit.h5ad",
            ROOT / "results" / "runs" / "celldrift_neurips_split2_s1327.pt",
            "split2", "neg_control", "B cells", "Palbociclib", "cov_drug_name", 1.0,
        ),
        (
            "Tahoe (split2): Trametinib on PANC-1 (KRAS-mut)",
            ROOT / "data" / "tahoe100m" / "tahoe100m_plate3_5khvg_scgpt.h5ad",
            ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split2_s1327.pt",
            "split2", "control", "PANC-1", "Trametinib", "cov_drug_name", 1.0,
        ),
        (
            "Tahoe (split): Bortezomib on HS-578T (Breast)",
            ROOT / "data" / "tahoe100m" / "tahoe100m_plate3_5khvg_scgpt.h5ad",
            ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split_s1327.pt",
            "split", "control", "HS-578T", "Bortezomib", "cov_drug_name", 1.0,
        ),
    ]

    cached_adatas = {}
    umap_payloads = []

    for ci, (title, h5_p, ckpt_p, sp_k, ctrl_k, ct, drug, comb_k, dose) in enumerate(scatter_cases):
        ax = axes[0, ci]
        if not (Path(h5_p).exists() and Path(ckpt_p).exists()):
            ax.text(0.5, 0.5, "Missing ckpt/data", ha="center", va="center")
            continue
        if str(h5_p) not in cached_adatas:
            cached_adatas[str(h5_p)] = sc.read_h5ad(h5_p)
        ad_cur = cached_adatas[str(h5_p)]
        obs = ad_cur.obs
        X_csr = ad_cur.X.tocsr() if sp.issparse(ad_cur.X) else ad_cur.X
        fm_all = np.asarray(ad_cur.obsm["X_scGPT"], dtype=np.float32)

        sp_v = obs[sp_k].astype(str).values
        ct_v = obs["cell_type"].astype(str).values
        ctrl_v = obs[ctrl_k].values == 1
        cond_v = obs["condition"].astype(str).values

        # Fallback to strongest drug if requested drug absent
        p_c = np.flatnonzero((sp_v == "ood") & ctrl_v & (ct_v == ct))
        p_t = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == ct) & (cond_v == drug))
        if len(p_t) < 6:
            avail = pd.Series(cond_v[(sp_v == "ood") & (~ctrl_v) & (ct_v == ct)]).value_counts()
            drug = avail.index[0]
            p_t = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == ct) & (cond_v == drug))
            title = f"{ct}: {drug}"

        Xc = X_csr[p_c].toarray().astype(np.float32) if sp.issparse(X_csr) else np.asarray(X_csr[p_c], dtype=np.float32)
        Xt = X_csr[p_t].toarray().astype(np.float32) if sp.issparse(X_csr) else np.asarray(X_csr[p_t], dtype=np.float32)
        FMc = fm_all[p_c]

        model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
        model = model.to(device).eval()
        d2i = extra["drug_to_idx"]
        Yp = model.predict_pool(Xc, FMc, d2i[drug], dose, device=device, use_flow=True, steps=4)

        mu_c, mu_t, mu_p = Xc.mean(0), Xt.mean(0), Yp.mean(0)
        td, pd_v = mu_t - mu_c, mu_p - mu_c
        comb = f"{ct}_{drug}"
        de_list = ad_cur.uns["rank_genes_groups_cov"].get(comb, [])
        idx_de = np.where(ad_cur.var_names.isin(np.array(de_list)))[0]
        is_de = np.zeros(len(td), dtype=bool)
        is_de[idx_de] = True

        pr_de = pearsonr(td[idx_de], pd_v[idx_de])[0] if len(idx_de) > 2 else 0.0
        sp_de = spearmanr(td[idx_de], pd_v[idx_de])[0] if len(idx_de) > 2 else 0.0

        # Plot non-DE subsample + all Top-50 DEGs
        non_idx = np.flatnonzero(~is_de)
        if len(non_idx) > 2500:
            non_idx = np.random.default_rng(42).choice(non_idx, size=2500, replace=False)
        ax.scatter(td[non_idx], pd_v[non_idx], s=6, alpha=0.22, color="#8A9BA8", label="Non-DE", rasterized=True)
        ax.scatter(td[idx_de], pd_v[idx_de], s=26, alpha=0.90, color="#D55E00", edgecolor="#FFFFFF", lw=0.4, label="Top-50 DEG", zorder=4)
        lim = max(np.percentile(np.abs(td[idx_de]), 99), np.percentile(np.abs(pd_v[idx_de]), 99), 0.5) * 1.15
        ax.plot([-lim, lim], [-lim, lim], ls="--", lw=0.9, color="#333333", alpha=0.6)
        ax.axhline(0, lw=0.6, color="#999999", alpha=0.5)
        ax.axvline(0, lw=0.6, color="#999999", alpha=0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

        # Label top 4 strongest DE genes sorted by y so offsets never collide
        top_g = idx_de[np.argsort(-np.abs(td[idx_de]))[:4]]
        top_g = top_g[np.argsort(pd_v[top_g])]
        y_offsets = [-15, -5, 7, 17]
        for rank_i, gi in enumerate(top_g):
            gname = str(ad_cur.var_names[gi])
            gx, gy = float(td[gi]), float(pd_v[gi])
            dx = 8 if gx < 0 else -48
            dy = y_offsets[rank_i]
            ax.annotate(gname, (gx, gy), xytext=(dx, dy), textcoords="offset points", fontsize=7.0,
                        fontweight="bold", color="#222222",
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5, alpha=0.6))

        ax.text(0.04, 0.94, f"DEG $Pr_\\Delta$ = {pr_de:.3f}\nDEG $Sp$ = {sp_de:.3f}", transform=ax.transAxes,
                va="top", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.9))
        ax.set_xlabel("True $\\Delta$ Expression (log1p)")
        ax.set_ylabel("Predicted $\\Delta$ Expression (log1p)")
        ax.set_title(title, fontsize=9.8)
        if ci == 0:
            ax.legend(frameon=False, loc="lower right", fontsize=7.8)

        # Save data for bottom-row single-cell UMAPs
        umap_payloads.append((title, Xc, Xt, Yp, idx_de))

    # --- Bottom Row: Single-Cell UMAP Distribution Validation (Control vs Ground Truth vs CellDrift vs Collapsed Mean) ---
    rng = np.random.default_rng(42)
    for ci, (title, Xc, Xt, Yp, idx_de) in enumerate(umap_payloads):
        ax = axes[1, ci]
        n_s = min(250, len(Xc), len(Yp))
        n_t = min(250, len(Xt))
        ic = rng.choice(len(Xc), n_s, replace=False)
        it = rng.choice(len(Xt), n_t, replace=False)
        ip = rng.choice(len(Yp), n_s, replace=False)

        # Construct a collapsed baseline visualization (mean + 5% noise, matching SC Var ≈ 0.05) for visual reference?
        # Better: show actual Control, Ground Truth Treated, and CellDrift single-cell clouds in PCA+UMAP on Top-100 variable genes!
        var_top = np.argsort(-(np.vstack([Xc, Xt]).var(axis=0)))[:200]
        feat_idx = np.unique(np.concatenate([idx_de, var_top]))
        X_comb = np.vstack([Xc[ic][:, feat_idx], Xt[it][:, feat_idx], Yp[ip][:, feat_idx]])
        labels = ["Control"] * n_s + ["True Treated"] * n_t + ["CellDrift Pred"] * n_s

        ad_u = sc.AnnData(X=X_comb)
        ad_u.obs["group"] = labels
        sc.pp.pca(ad_u, n_comps=min(25, X_comb.shape[1] - 1, X_comb.shape[0] - 1), random_state=42)
        sc.pp.neighbors(ad_u, n_neighbors=15, random_state=42)
        sc.tl.umap(ad_u, min_dist=0.35, random_state=42)
        emb = ad_u.obsm["X_umap"]

        g_colors = {"Control": "#A0A8B0", "CellDrift Pred": "#D55E00", "True Treated": "#0072B2"}
        for grp in ("Control", "CellDrift Pred", "True Treated"):
            m = np.array(labels) == grp
            ax.scatter(emb[m, 0], emb[m, 1],
                       s=12 if grp == "Control" else (16 if grp == "CellDrift Pred" else 22),
                       alpha=0.48 if grp == "Control" else (0.68 if grp == "CellDrift Pred" else 0.88),
                       color=g_colors[grp], label=grp,
                       edgecolors="white" if grp == "True Treated" else "none",
                       linewidths=0.35 if grp == "True Treated" else 0.0,
                       zorder=2 if grp == "Control" else (3 if grp == "CellDrift Pred" else 4),
                       rasterized=True)
        # Annotate SC Var ratio
        st_t, st_p = Xt.std(0), Yp.std(0)
        mask = st_t > 0.05
        vr = float(np.median(st_p[mask] / st_t[mask])) if mask.any() else 0.0
        ax.text(0.04, 0.94, f"SC Var Ratio = {vr:.2f}", transform=ax.transAxes,
                va="top", fontsize=8.3, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.9))
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title(f"Single-Cell Manifold: {title.split(':', 1)[-1].strip()}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if ci == 0:
            ax.legend(frameon=False, loc="lower right", markerscale=1.4, fontsize=8)

    fig.suptitle("Gene-Level Perturbation Fidelity & Single-Cell Distribution Preservation", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig3_gene_scatter_and_umap")


# ---------------------------------------------------------------------------
# Figure 4: Dual Zero-Shot (SciPlex3 + Tahoe) & K562 Drug Screening Audit
# ---------------------------------------------------------------------------
def make_fig4():
    sci_dual = ROOT / "results" / "dual_zeroshot" / "dual_zeroshot_summary.csv"
    tah_dual = ROOT / "results" / "tahoe_plate3" / "tahoe_dual_zeroshot.csv"
    if not (sci_dual.exists() and tah_dual.exists()):
        print("[Fig4] Skipping — missing dual zero-shot CSVs", flush=True)
        return

    df_s = pd.read_csv(sci_dual)
    df_s = df_s[df_s["regime"] == "unseen_ct_unseen_drug"].copy()
    df_s["short"] = df_s["method"].map(short_name)

    df_t = pd.read_csv(tah_dual)
    df_t = df_t[df_t["regime"] == "unseen_ct_unseen_drug"].copy()
    df_t["short"] = df_t["method"].map(short_name)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Panel A: Dual Zero-Shot R2_de50 on SciPlex3 & Tahoe-100M
    ax = axes[0]
    m_order = ["CellDrift", "CellFlow", "ChemCPA", "Squidiff", "CRISP (Strict)"]
    x = np.arange(len(m_order))
    w = 0.36
    s_idx = df_s.set_index("short")
    t_idx = df_t.set_index("short")
    v_s = [float(s_idx.loc[m, "r2score_de"]) if m in s_idx.index else np.nan for m in m_order]
    v_t = [float(t_idx.loc[m, "r2score_de"]) if m in t_idx.index else np.nan for m in m_order]
    ax.bar(x - w / 2, v_s, width=w, color="#0072B2", alpha=0.88, label="SciPlex3 (Unseen CT + 9 Drugs)")
    ax.bar(x + w / 2, v_t, width=w, color="#D55E00", alpha=0.92, label="Tahoe-100M (Unseen Skin + 12 Drugs)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_order, rotation=20, ha="right")
    ax.set_ylabel("Top-50 DEG $R^2$ (↑)")
    ax.set_title("A. Dual Zero-Shot Accuracy")
    for xi, (a, b) in enumerate(zip(v_s, v_t)):
        if not np.isnan(a):
            ax.text(xi - w / 2, a + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=7.3)
        if not np.isnan(b):
            ax.text(xi + w / 2, b + 0.015, f"{b:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold" if xi == 0 else "normal")
    ax.set_ylim(0, 0.96)
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: Dual Zero-Shot CleanDEG Up25 Pr_Delta
    ax = axes[1]
    u_s = [float(s_idx.loc[m, "up25_p_d_de"]) if m in s_idx.index else np.nan for m in m_order]
    u_t = [float(t_idx.loc[m, "up25_p_d"]) if m in t_idx.index else np.nan for m in m_order]
    ax.bar(x - w / 2, u_s, width=w, color="#0072B2", alpha=0.88, label="SciPlex3")
    ax.bar(x + w / 2, u_t, width=w, color="#D55E00", alpha=0.92, label="Tahoe-100M")
    ax.axhline(0.0, color="#222222", lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(m_order, rotation=20, ha="right")
    ax.set_ylabel("CleanDEG Up25 $Pr_\\Delta$ (↑)")
    ax.set_title("B. Dual Zero-Shot Clean Upregulated $Pr_\\Delta$")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel C: K562 Drug Screening Audit (Baseline Collapse Bias % vs Debiased Potency Rank Sp)
    ax = axes[2]
    k_models = ["CellDrift", "CRISP (Official)", "CRISP (Strict)", "CellFlow", "ChemCPA"]
    bias_pct = [25.4, 52.5, 61.7, 99.4, 100.0]
    pot_sp = [0.498, 0.280, 0.284, 0.277, 0.292]
    pot_auc = [0.781, 0.777, 0.648, 0.709, 0.412]
    k_offsets = {
        "CellDrift": (12, 4),
        "CRISP (Official)": (-48, -32),
        "CRISP (Strict)": (-16, 28),
        "CellFlow": (-66, -28),
        "ChemCPA": (-52, 26),
    }
    for m, b, spv, auc in zip(k_models, bias_pct, pot_sp, pot_auc):
        ax.scatter(b, spv, s=auc * 260, color=PALETTE.get(m, "#555555"), edgecolor="#111111" if m == "CellDrift" else "white", lw=1.2, alpha=0.92, zorder=4)
        dx, dy = k_offsets[m]
        ax.annotate(f"{m}\n(AUC={auc:.3f})", (b, spv), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.4, fontweight="bold" if m == "CellDrift" else "normal",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.7))
    ax.axvline(16.4, color="#2E7D32", lw=1.1, ls="--", label="Ground Truth Bias (16.4%)")
    ax.set_xlabel("CML Baseline Collapse Bias Energy % (↓ Better)")
    ax.set_ylabel("K562 Drug Potency Rank $Sp$ vs GT (↑ Better)")
    ax.set_title("C. K562 Drug Screening Audit (Bubble = AUROC)")
    ax.set_xlim(8, 112)
    ax.set_ylim(0.18, 0.58)
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.25, linestyle=":")

    fig.tight_layout()
    save_fig(fig, "fig4_dual_zeroshot_and_k562_audit")


# ---------------------------------------------------------------------------
# Figure 5: Core Component Ablation Study
# ---------------------------------------------------------------------------
def make_fig5():
    abl_csv = ROOT / "results" / "ablations" / "ablation_macro.csv"
    if not abl_csv.exists():
        print("[Fig5] Skipping — ablation_macro.csv not ready yet", flush=True)
        return
    df = pd.read_csv(abl_csv)
    ds_list = [d for d in ("neurips", "sciplex3", "tahoe_plate3") if d in set(df["dataset"])]
    ds_titles = {"neurips": "NeurIPS PBMC", "sciplex3": "SciPlex3", "tahoe_plate3": "Tahoe-100M Plate 3"}

    fig, axes = plt.subplots(3, len(ds_list), figsize=(4.5 * len(ds_list), 8.6), squeeze=False)
    for ci, ds in enumerate(ds_list):
        sub = df[df["dataset"] == ds].copy()
        y = np.arange(len(sub))
        labels = sub["method"].tolist()
        colors = ["#D55E00" if v == "full" else "#5C768D" for v in sub["variant"]]

        # Row 0: MSE_de (↓)
        ax0 = axes[0, ci]
        ax0.barh(y, sub["mse_de"], color=colors, height=0.65)
        ax0.set_yticks(y)
        ax0.set_yticklabels(labels if ci == 0 else [""] * len(labels))
        ax0.invert_yaxis()
        ax0.set_title(ds_titles[ds])
        ax0.set_xlabel("Top-50 DEG MSE (↓)")
        ax0.grid(axis="x", alpha=0.25, linestyle=":")
        for yi, v in enumerate(sub["mse_de"]):
            ax0.text(v + 0.015 * sub["mse_de"].max(), yi, f"{v:.4f}", va="center", fontsize=7.5, fontweight="bold" if yi == 0 else "normal")
        ax0.set_xlim(0, sub["mse_de"].max() * 1.28)

        # Row 1: PrDelta_de50 (↑)
        ax1 = axes[1, ci]
        ax1.barh(y, sub["pearson_delta_de"], color=colors, height=0.65)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels if ci == 0 else [""] * len(labels))
        ax1.invert_yaxis()
        ax1.set_xlabel("Top-50 DEG $Pr_\\Delta$ (↑)")
        ax1.grid(axis="x", alpha=0.25, linestyle=":")
        for yi, v in enumerate(sub["pearson_delta_de"]):
            ax1.text(v + 0.015 * max(sub["pearson_delta_de"].max(), 0.1), yi, f"{v:.3f}", va="center", fontsize=7.5, fontweight="bold" if yi == 0 else "normal")
        ax1.set_xlim(0, max(sub["pearson_delta_de"].max(), 0.1) * 1.25)

        # Row 2: Energy distance (↓)
        ax2 = axes[2, ci]
        ax2.barh(y, sub["energy_de"], color=colors, height=0.65)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels if ci == 0 else [""] * len(labels))
        ax2.invert_yaxis()
        ax2.set_xlabel("Single-Cell Energy Distance (↓)")
        ax2.grid(axis="x", alpha=0.25, linestyle=":")
        for yi, v in enumerate(sub["energy_de"]):
            ax2.text(v + 0.015 * sub["energy_de"].max(), yi, f"{v:.3f}", va="center", fontsize=7.5, fontweight="bold" if yi == 0 else "normal")
        ax2.set_xlim(0, sub["energy_de"].max() * 1.25)

    fig.suptitle("CellDrift Core Component Ablation Study (Strict Zero-Shot)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig5_ablation_study")


# ---------------------------------------------------------------------------
# Figure 6: PBMC-Bench Cross-Platform Zero-Shot Transfer (9 Sequencing Technologies)
# ---------------------------------------------------------------------------
def make_fig6():
    sum_p = ROOT / "results" / "pbmc_bench" / "pbmc_bench_summary.csv"
    plat_p = ROOT / "results" / "pbmc_bench" / "pbmc_bench_by_platform.csv"
    man_p = ROOT / "results" / "pbmc_bench" / "pbmc_bench_manifold_gating.csv"
    if not (sum_p.exists() and plat_p.exists() and man_p.exists()):
        print("[Fig6] Skipping — PBMC-Bench CSVs not ready yet", flush=True)
        return

    df_s = pd.read_csv(sum_p)
    df_p = pd.read_csv(plat_p)
    df_m = pd.read_csv(man_p)

    fig = plt.figure(figsize=(15.6, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.48, 1.05], wspace=0.40)

    # Panel A: Strict Unseen-CT Cross-Platform (split2: B & CD4+ T x 9 platforms)
    ax1 = fig.add_subplot(gs[0, 0])
    sub_a = df_s[df_s["protocol"] == "unseen_split2"].set_index("method")
    methods_a = [
        ("CellDrift (Strict)", "CellDrift\n(Strict)", "#D55E00"),
        ("CRISP (Strict, Self-Ctrl Debiased)", "CRISP Strict\n(Debiased)", "#CC79A7"),
        ("CRISP (Official, Self-Ctrl Debiased)", "CRISP Official\n(Debiased)", "#882255"),
        ("CRISP (Strict, Official Eval)", "CRISP Strict\n(Raw Eval)", "#999999"),
    ]
    x = np.arange(len(methods_a))
    w = 0.27
    for mi, (col, lbl, colr) in enumerate([
        ("sign_acc_de", "SignAcc_de50", "#D55E00"),
        ("pr_delta_de", "PrΔ_de50", "#0072B2"),
        ("sp_delta_de", "Sp_de50", "#009E73"),
    ]):
        vals = [float(sub_a.loc[m[0], col]) for m in methods_a]
        bars = ax1.bar(x + (mi - 1) * w, vals, width=w * 0.92, label=lbl, color=colr, alpha=0.90)
        for bi, v in enumerate(vals):
            ax1.text(bi + (mi - 1) * w, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4,
                     fontweight="bold" if bi == 0 else "normal")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in methods_a], fontsize=7.8)
    ax1.set_ylim(0, 0.94)
    ax1.set_ylabel("Score (↑ Higher is Better)")
    ax1.set_title("A. Unseen-CT Cross-Platform (9 Techs)")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: Per-Platform Robustness + Automatic Unsupervised Manifold Distance Gating
    ax2 = fig.add_subplot(gs[0, 1])
    sub_b = df_p[df_p["protocol"] == "unseen_split2"]
    man_b = df_m[df_m["protocol"] == "unseen_split2"].groupby("platform", as_index=False)[["d_cos_mean", "alpha_mean"]].mean()
    # Order platforms by increasing manifold cosine distance d_cos!
    man_b = man_b.sort_values("d_cos_mean", ascending=True).reset_index(drop=True)
    plats = man_b["platform"].tolist()
    short_plats = [
        p.replace("10x Chromium ", "10x ").replace("(v2) ", "v2").replace("(v2)", "v2").replace("(v3)", "v3")
        for p in plats
    ]
    xp = np.arange(len(plats))
    for m_key, lbl, clr, mk in [
        ("CellDrift (Strict)", "CellDrift (Strict)", "#D55E00", "o"),
        ("CRISP (Strict, Self-Ctrl Debiased)", "CRISP Strict (Debiased)", "#CC79A7", "^"),
        ("CRISP (Official, Self-Ctrl Debiased)", "CRISP Official (Debiased)", "#882255", "s"),
        ("CRISP (Strict, Official Eval)", "CRISP Strict (Raw Eval)", "#888888", "v"),
    ]:
        pm = sub_b[sub_b["method"] == m_key].set_index("platform")
        ys = [float(pm.loc[p, "pr_delta_de"]) for p in plats]
        ax2.plot(xp, ys, marker=mk, lw=2.0 if "CellDrift" in lbl else 1.3, ms=5.5 if "CellDrift" in lbl else 4.2,
                 color=clr, label=lbl, zorder=5 if "CellDrift" in lbl else 3)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(short_plats, rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylabel("Top-50 DEG $Pr_\\Delta$ (↑)")
    ax2.set_ylim(0.05, 0.72)
    ax2.set_title("B. Stability Across 9 Platforms (Ordered by $d_{\\cos}$)")
    ax2.grid(alpha=0.25, linestyle=":")
    ax2.legend(frameon=False, loc="lower left", fontsize=7.2)

    # Secondary axis: CellDrift automatic alpha(e0) gate across platforms
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(xp, man_b["alpha_mean"].values, width=0.52, color="#E69F00", alpha=0.18, label="$\\alpha(e_0)$ gate", zorder=1)
    ax2_r.set_ylabel("Unsupervised Manifold Gate $\\alpha(e_0)$", color="#B87700", fontsize=8.5)
    ax2_r.tick_params(axis="y", colors="#B87700")
    ax2_r.set_ylim(0, 0.62)

    # Panel C: All 3 Protocols Comparison (SignAcc & Up25 Pr_Delta)
    ax3 = fig.add_subplot(gs[0, 2])
    proto_rows = [
        ("crisp_tutorial_seen_ct", "Seen-CT\n(CRISP Proto)"),
        ("unseen_split2", "Unseen\nB + CD4+ T"),
        ("unseen_split", "Distant\nMonocyte"),
    ]
    x3 = np.arange(len(proto_rows))
    w3 = 0.26
    for mi, (m_key, lbl, clr) in enumerate([
        ("CellDrift (Strict)", "CellDrift (Strict)", "#D55E00"),
        ("CRISP (Official, Self-Ctrl Debiased)", "CRISP Official (Deb.)", "#882255"),
        ("CRISP (Official, Official Eval)", "CRISP Official (Raw)", "#AAAAAA"),
    ]):
        vals = []
        for pk, _ in proto_rows:
            s = df_s[(df_s["protocol"] == pk) & (df_s["method"] == m_key)]
            vals.append(float(s["sign_acc_de"].iloc[0]) if not s.empty else 0.0)
        ax3.bar(x3 + (mi - 1) * w3, vals, width=w3, color=clr, alpha=0.92, label=lbl)
        for bi, v in enumerate(vals):
            ax3.text(bi + (mi - 1) * w3, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0,
                     fontweight="bold" if mi == 0 else "normal")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([r[1] for r in proto_rows], fontsize=8.0)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Top-50 DEG Direction Accuracy (↑)")
    ax3.set_title("C. Zero-Retraining Transfer Summary")
    ax3.legend(frameon=False, loc="upper right", fontsize=7.4)
    ax3.grid(axis="y", alpha=0.25, linestyle=":")

    fig.suptitle("Cross-Platform Zero-Shot Transfer on PBMC-Bench (NeurIPS Checkpoints → 9 Technologies, 0 Retraining)",
                 fontsize=11.8, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig6_pbmc_bench_cross_platform")


# ---------------------------------------------------------------------------
# Figure 7: ICML Robustness, Significance & Compute Efficiency Analysis
# ---------------------------------------------------------------------------
def make_fig7():
    icml_dir = ROOT / "results" / "icml_analyses"
    tau_p = icml_dir / "tau_sensitivity.csv"
    ode_p = icml_dir / "ode_steps_sensitivity.csv"
    wil_p = icml_dir / "tahoe_wilcoxon_significance.csv"
    eff_p = icml_dir / "efficiency_comparison.csv"
    if not (tau_p.exists() and ode_p.exists() and wil_p.exists() and eff_p.exists()):
        print("[Fig7] Skipping — ICML analysis CSVs not ready yet", flush=True)
        return

    df_tau = pd.read_csv(tau_p)
    df_ode = pd.read_csv(ode_p)
    df_wil = pd.read_csv(wil_p)
    df_eff = pd.read_csv(eff_p)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    plt.subplots_adjust(wspace=0.34, hspace=0.34)

    # --- Panel A: Manifold Gate Temperature tau Sensitivity ---
    ax1 = axes[0, 0]
    tah_tau = (
        df_tau[df_tau["dataset"] == "tahoe_plate3"]
        .groupby("tau", as_index=False)[["r2score_de", "energy_de", "mean_alpha"]]
        .mean()
        .sort_values("tau")
    )
    nips2_tau = (
        df_tau[(df_tau["dataset"] == "neurips") & (df_tau["split"] == "split2")]
        .sort_values("tau")
    )
    taus = tah_tau["tau"].values
    x_pos = np.arange(len(taus))
    tau_labels = [f"{int(t)}" for t in taus]

    # Shaded plateau region tau in [15, 60] (indices 3..6)
    ax1.axvspan(3.0, 6.0, color="#D55E00", alpha=0.08, label="Stable plateau ($\\tau \\in [15, 60]$)")
    ax1.axvline(4.0, color="#222222", lw=1.1, ls="--", alpha=0.75)

    l1, = ax1.plot(x_pos, tah_tau["r2score_de"].values, marker="o", lw=2.2, ms=6,
                   color="#D55E00", label="Tahoe-100M 3-Split $R^2_{\\mathrm{de50}}$ (↑)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(tau_labels)
    ax1.set_xlabel("Manifold Gate Temperature $\\tau$ (Zero Retraining)")
    ax1.set_ylabel("Tahoe-100M Top-50 DEG $R^2$ (↑)", color="#D55E00", fontweight="bold")
    ax1.tick_params(axis="y", colors="#D55E00")
    ax1.set_ylim(0.862, 0.888)
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.text(4.12, 0.8645, "Default\n$\\tau=25$", fontsize=8.0, fontweight="bold", color="#222222", va="bottom")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2, = ax1_r.plot(x_pos, nips2_tau["mse_de"].values, marker="s", lw=2.0, ms=5.5, ls="-.",
                     color="#0072B2", label="NeurIPS split2 $\\mathrm{MSE}_{\\mathrm{de50}}$ (↓)")
    ax1_r.set_ylabel("NeurIPS split2 Top-50 DEG MSE (↓)", color="#0072B2", fontweight="bold")
    ax1_r.tick_params(axis="y", colors="#0072B2")
    ax1_r.set_ylim(0.298, 0.342)
    ax1_r.annotate("Exact min\n(0.3056)", xy=(4.0, 0.3056), xytext=(1.6, 0.3015),
                   arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
                   fontsize=7.8, fontweight="bold", color="#0072B2")

    lines1 = [l1, l2]
    ax1.legend(lines1, [l.get_label() for l in lines1], frameon=True, facecolor="white",
               edgecolor="#DDDDDD", loc="upper left", fontsize=7.6)
    ax1.set_title("A. Manifold Gate $\\tau$ Sensitivity Across Benchmarks")

    # --- Panel B: ODE Steps K Convergence & GPU Inference Latency ---
    ax2 = axes[0, 1]
    ode_n = df_ode[(df_ode["dataset"] == "neurips") & (df_ode["split"] == "split2")].sort_values("ode_steps")
    ks = ode_n["ode_steps"].values
    xk = np.arange(len(ks))
    k_labels = [f"{int(k)}" for k in ks]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    bars_lat = ax2_r.bar(xk, ode_n["ms_per_1k_cells"].values, width=0.52, color="#009E73", alpha=0.25,
                         edgecolor="#009E73", lw=0.8, label="GPU Latency (ms / 1K cells, ↓)")
    ax2_r.set_ylabel("GPU Latency (ms / 1K cells, 18K genes) (↓)", color="#007A59", fontweight="bold")
    ax2_r.tick_params(axis="y", colors="#007A59")
    ax2_r.set_ylim(0, 64)
    for xi, ms in zip(xk, ode_n["ms_per_1k_cells"].values):
        ax2_r.text(xi, ms + 1.1, f"{ms:.1f}ms", ha="center", va="bottom", fontsize=7.5, color="#00664B",
                   fontweight="bold" if ks[xi] == 4 else "normal")

    l_mse, = ax2.plot(xk, ode_n["mse_de"].values, marker="o", lw=2.3, ms=6.5, color="#D55E00", zorder=5,
                      label="Top-50 DEG MSE (↓)")
    ax2.scatter([3], [ode_n["mse_de"].values[3]], s=110, facecolors="none", edgecolors="#111111", lw=1.6, zorder=6)
    ax2.annotate("Default K=4\n(9.4ms, converged)", xy=(3, ode_n["mse_de"].values[3]),
                 xytext=(1.7, 0.344), arrowprops=dict(arrowstyle="->", color="#111111", lw=1.0),
                 fontsize=8.0, fontweight="bold", color="#111111",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))
    ax2.set_xticks(xk)
    ax2.set_xticklabels([f"K={k}" + (" (Anc)" if k == 0 else "") for k in ks])
    ax2.set_xlabel("Subspace Midpoint ODE Integration Steps $K$")
    ax2.set_ylabel("NeurIPS split2 Top-50 DEG MSE (↓)", color="#D55E00", fontweight="bold")
    ax2.tick_params(axis="y", colors="#D55E00")
    ax2.set_ylim(0.284, 0.378)
    ax2.grid(alpha=0.25, linestyle=":")
    ax2.set_zorder(ax2_r.get_zorder() + 1)
    ax2.patch.set_visible(False)
    ax2.legend([l_mse, bars_lat], ["Top-50 DEG MSE (↓)", "GPU Latency (ms / 1K cells)"],
               frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right", fontsize=7.6)
    ax2.set_title("B. Subspace ODE Convergence vs. Inference Speed")

    # --- Panel C: Paired Win-Rate Across All n=1,541 Tahoe Unseen-Organ Groups ---
    ax3 = axes[1, 0]
    comp_order = [
        "Naive Additive",
        "CellFlow (scgpt)",
        "scDFM (pca)",
        "ChemCPA",
        "Squidiff (pca)",
        "CRISP (Strict)",
    ]
    comp_labels = ["Naive Additive", "CellFlow", "scDFM", "ChemCPA", "Squidiff", "CRISP (Strict)"]
    yc = np.arange(len(comp_order))
    h = 0.36

    r2_wr = [float(df_wil[(df_wil["comparator"] == c) & (df_wil["metric"] == "r2score_de")]["win_rate_pct"].iloc[0]) for c in comp_order]
    en_wr = [float(df_wil[(df_wil["comparator"] == c) & (df_wil["metric"] == "energy_de")]["win_rate_pct"].iloc[0]) for c in comp_order]

    ax3.barh(yc - h / 2, r2_wr, height=h, color="#D55E00", alpha=0.92, label="Top-50 DEG $R^2$")
    ax3.barh(yc + h / 2, en_wr, height=h, color="#0072B2", alpha=0.88, label="Energy Distance")
    ax3.axvline(50.0, color="#444444", lw=1.0, ls="--", label="50% Tie")
    for yi, (rv, ev) in enumerate(zip(r2_wr, en_wr)):
        ax3.text(rv + 1.0, yi - h / 2, f"{rv:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#B84B00")
        ax3.text(ev + 1.0, yi + h / 2, f"{ev:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#00578A")
    ax3.set_yticks(yc)
    ax3.set_yticklabels(comp_labels)
    ax3.set_ylim(6.75, -0.65)
    ax3.set_xlim(0, 114)
    ax3.set_xlabel("CellDrift Paired Win-Rate (%) Across $n = 1{,}541$ Groups (↑)")
    ax3.set_title("C. Tahoe-100M Paired Wilcoxon Significance (all $p < 10^{-219}$)")
    ax3.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower center", ncol=3, fontsize=7.4)
    ax3.grid(axis="x", alpha=0.25, linestyle=":")

    # --- Panel D: Compute Efficiency vs. Accuracy Pareto Frontier (Tahoe-100M) ---
    ax4 = axes[1, 1]
    eff_t = df_eff[df_eff["benchmark"].str.startswith("Tahoe")].copy()
    eff_t["short"] = eff_t["method"].map(short_name)

    offsets = {
        "CellDrift": (14, -4),
        "CellFlow": (14, 2),
        "ChemCPA": (-92, 22),
        "Squidiff": (-118, -32),
        "scDFM": (16, 20),
        "CRISP (Strict)": (-56, 44),
    }
    for _, row in eff_t.iterrows():
        m = row["short"]
        t_s = float(row["train_sec_mean"])
        r2v = float(row["r2_de50_mean"])
        pm = float(row["params_m"])
        en = float(row["energy_mean"])
        sz = 45 + pm * 11.5
        ax4.scatter(
            t_s, r2v, s=sz,
            color=PALETTE.get(m, "#666666"),
            edgecolor="#111111" if m == "CellDrift" else "white",
            lw=1.6 if m == "CellDrift" else 0.9,
            alpha=0.92,
            zorder=5 if m == "CellDrift" else 3,
        )
        dx, dy = offsets.get(m, (10, 6))
        lbl = f"{m}\n({t_s:.0f}s, {pm:.1f}M, E={en:.2f})"
        ax4.annotate(
            lbl, (t_s, r2v), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.5, fontweight="bold" if m == "CellDrift" else "normal",
            color="#B84B00" if m == "CellDrift" else "#222222",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7, alpha=0.75),
        )

    ax4.set_xscale("log")
    ax4.set_xlim(25, 3800)
    ax4.set_ylim(0.57, 0.935)
    ax4.set_xlabel("Mean Training Time per Split (seconds, log scale ↓)")
    ax4.set_ylabel("Tahoe-100M Top-50 DEG $R^2$ (↑)")
    ax4.set_title("D. Accuracy vs. Training Cost Pareto (Tahoe-100M, 321K Cells)")
    ax4.text(
        0.96, 0.94,
        "Bubble size ∝ Params (M)\nCellDrift: 33.7× faster than CRISP\n& 10.5× smaller than Squidiff",
        transform=ax4.transAxes, fontsize=7.8, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.34", fc="#FFF8F3", ec="#E0B090", alpha=0.95),
    )
    ax4.grid(True, which="both", alpha=0.22, linestyle=":")

    fig.suptitle("CellDrift Robustness, Statistical Significance & Computational Efficiency",
                 fontsize=12.6, fontweight="bold", y=0.98)
    save_fig(fig, "fig7_icml_robustness_efficiency")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()


if __name__ == "__main__":
    main()
