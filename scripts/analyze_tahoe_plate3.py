#!/usr/bin/env python3
"""Specialized biological & mechanistic analyses on Tahoe-100M Plate 3 Cross-Organ Benchmark.

Generates `/home1/lihx/CellDrift/results/tahoe_plate3/tahoe_specialized_analyses.md` + CSVs:
  1. Multi-Organ Manifold Distance (`d_cos`) vs CellDrift Gating `alpha(e0)` vs Performance across
     all 17 unseen OOD cell lines (Breast, CNS/Brain, Pancreas, Liver, Skin).
  2. Driver-Mutation Specificity (`BRAF`, `KRAS`, `TP53`, `PIK3CA`): Mutant vs WT accuracy AND
     differential response correlation `corr(pred_mut - pred_wt, true_mut - true_wt)` for targeted
     inhibitors (where Naive Additive is mathematically 0).
  3. Mechanism-of-Action (`moa_fine`) stratified comparison across all learned models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/home1/lihx/CellDrift")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from celldrift import CellDriftModel, DATASET_PRESETS  # noqa: E402

H5AD_PATH = ROOT / "data" / "tahoe100m" / "tahoe100m_plate3_5khvg_scgpt.h5ad"
RES_ROOT = ROOT / "results" / "tahoe_plate3"

ORGAN_SPLITS = ("split", "split2", "split3")
MODELS = (
    ("CellDrift", "celldrift", "celldrift_tahoe_plate3_{sp}_s1327"),
    ("CellFlow", "cellflow", "cellflow_tahoe_plate3_{sp}_s1327"),
    ("CRISP (Strict)", "crisp", "crisp_tahoe_plate3_{sp}_s1327"),
    ("ChemCPA", "chemcpa", "chemcpa_tahoe_plate3_{sp}_s1327"),
    ("Squidiff", "squidiff", "squidiff_tahoe_plate3_{sp}_s1327"),
    ("scDFM", "scdfm", "scdfm_tahoe_plate3_{sp}_s1327"),
    ("Naive Additive", "refs", "naive_additive_tahoe_plate3_{sp}_s1327"),
)


def load_per_group_tables() -> Dict[str, pd.DataFrame]:
    """Load OOD per-group CSVs across the 3 organ splits for every available model."""
    out: Dict[str, List[pd.DataFrame]] = {}
    for label, subdir, pat in MODELS:
        dfs = []
        for sp_key in ORGAN_SPLITS:
            stem = pat.format(sp=sp_key)
            csv_p = RES_ROOT / subdir / f"{stem}_ood_per_group.csv"
            if csv_p.exists():
                df = pd.read_csv(csv_p)
                df["split"] = sp_key
                dfs.append(df)
        if dfs:
            out[label] = pd.concat(dfs, ignore_index=True)
    return out


def analyze_manifold_gating(adata: sc.AnnData) -> pd.DataFrame:
    """Compute exact per-OOD-cell-line manifold cosine distance d_cos & CellDrift alpha(e0)."""
    obs = adata.obs
    fm_all = np.asarray(adata.obsm["X_scGPT"], dtype=np.float32)
    ctrl_vals = obs["control"].values == 1
    ct_vals = obs["cell_type"].astype(str).values
    org_map = obs[["cell_type", "organ", "has_KRAS", "has_BRAF", "has_TP53", "has_PIK3CA", "has_EGFR"]].drop_duplicates("cell_type").set_index("cell_type")

    rows = []
    for sp_key in ORGAN_SPLITS:
        ckpt_p = RES_ROOT / "celldrift" / f"celldrift_tahoe_plate3_{sp_key}_s1327.pt"
        if not ckpt_p.exists():
            continue
        model, _ = CellDriftModel.from_checkpoint(str(ckpt_p), map_location="cpu")
        model.eval()
        sp_vals = obs[sp_key].astype(str).values
        ood_cts = sorted(set(ct_vals[sp_vals == "ood"].tolist()))
        for ct in ood_cts:
            pos = np.flatnonzero((sp_vals == "ood") & ctrl_vals & (ct_vals == ct))
            if len(pos) < 5:
                continue
            e0 = torch.from_numpy(fm_all[pos])
            e0_norm = F.normalize(e0, p=2, dim=-1)
            sim_max = (e0_norm @ model.train_centroids.T).max(dim=-1).values
            d_cos = (1.0 - sim_max).clamp(min=0.0)
            alpha = torch.exp(-model.ood_tau * d_cos)
            # Also centroid-to-centroid cosine distance
            c_ood = F.normalize(e0.mean(dim=0, keepdim=True), p=2, dim=-1)
            c_sim = float((c_ood @ model.train_centroids.T).max().item())
            meta = org_map.loc[ct]
            rows.append(
                {
                    "split": sp_key,
                    "cell_type": ct,
                    "organ": str(meta["organ"]),
                    "d_cos_cell_mean": float(d_cos.mean().item()),
                    "d_cos_centroid": float(max(1.0 - c_sim, 0.0)),
                    "alpha_mean": float(alpha.mean().item()),
                    "alpha_med": float(alpha.median().item()),
                    "has_KRAS": int(meta["has_KRAS"]),
                    "has_BRAF": int(meta["has_BRAF"]),
                    "has_TP53": int(meta["has_TP53"]),
                    "has_PIK3CA": int(meta["has_PIK3CA"]),
                    "has_EGFR": int(meta["has_EGFR"]),
                }
            )
    return pd.DataFrame(rows)


def compute_driver_differential_specificity(adata: sc.AnnData) -> pd.DataFrame:
    """Test whether CellDrift predicts driver-mutation-dependent delta differences (mut - WT)
    on unseen OOD cell lines within the same organ split (Naive Additive is strictly 0)."""
    obs = adata.obs
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    fm_all = np.asarray(adata.obsm["X_scGPT"], dtype=np.float32)
    ctrl_vals = obs["control"].values == 1
    ct_vals = obs["cell_type"].astype(str).values
    cond_vals = obs["condition"].astype(str).values
    moa_map = obs.loc[~ctrl_vals, ["condition", "moa_fine"]].drop_duplicates("condition").set_index("condition")["moa_fine"].to_dict()
    ct_meta = obs[["cell_type", "organ", "has_KRAS", "has_BRAF", "has_TP53", "has_PIK3CA"]].drop_duplicates("cell_type").set_index("cell_type")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    for sp_key in ORGAN_SPLITS:
        ckpt_p = RES_ROOT / "celldrift" / f"celldrift_tahoe_plate3_{sp_key}_s1327.pt"
        if not ckpt_p.exists():
            continue
        model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
        model = model.to(device).eval()
        d2i = extra["drug_to_idx"]
        sp_vals = obs[sp_key].astype(str).values
        ood_cts = sorted(set(ct_vals[sp_vals == "ood"].tolist()))

        # Precompute OOD control pools & ground truth group means
        ctrl_pools = {}
        for ct in ood_cts:
            pc = np.flatnonzero((sp_vals == "ood") & ctrl_vals & (ct_vals == ct))
            Xc = X_csr[pc].toarray().astype(np.float32)
            ctrl_pools[ct] = {"X": Xc, "FM": fm_all[pc], "mean": Xc.mean(0)}

        # Check driver genes that have BOTH mutant and WT cell lines in this split's OOD set
        for drv in ("has_BRAF", "has_KRAS", "has_TP53", "has_PIK3CA"):
            mut_cts = [ct for ct in ood_cts if int(ct_meta.loc[ct, drv]) == 1]
            wt_cts = [ct for ct in ood_cts if int(ct_meta.loc[ct, drv]) == 0]
            if not mut_cts or not wt_cts:
                continue

            # Evaluate across all drugs present in >=1 mut and >=1 wt OOD line
            ood_drugs = sorted(set(cond_vals[(sp_vals == "ood") & (~ctrl_vals)].tolist()))
            diff_pccs, diff_sps = [], []
            targeted_pccs = []
            for d in ood_drugs:
                if d not in d2i:
                    continue
                t_mut, p_mut, t_wt, p_wt = [], [], [], []
                for ct in mut_cts:
                    pt = np.flatnonzero((sp_vals == "ood") & (~ctrl_vals) & (ct_vals == ct) & (cond_vals == d))
                    if len(pt) <= 5:
                        continue
                    yt = np.asarray(X_csr[pt].mean(axis=0)).ravel().astype(np.float32)
                    yp = model.predict_pool(ctrl_pools[ct]["X"], ctrl_pools[ct]["FM"], d2i[d], 1.0, device=device, use_flow=True, steps=4).mean(0)
                    t_mut.append(yt - ctrl_pools[ct]["mean"])
                    p_mut.append(yp - ctrl_pools[ct]["mean"])
                for ct in wt_cts:
                    pt = np.flatnonzero((sp_vals == "ood") & (~ctrl_vals) & (ct_vals == ct) & (cond_vals == d))
                    if len(pt) <= 5:
                        continue
                    yt = np.asarray(X_csr[pt].mean(axis=0)).ravel().astype(np.float32)
                    yp = model.predict_pool(ctrl_pools[ct]["X"], ctrl_pools[ct]["FM"], d2i[d], 1.0, device=device, use_flow=True, steps=4).mean(0)
                    t_wt.append(yt - ctrl_pools[ct]["mean"])
                    p_wt.append(yp - ctrl_pools[ct]["mean"])
                if not t_mut or not t_wt:
                    continue
                true_diff = np.mean(t_mut, axis=0) - np.mean(t_wt, axis=0)
                pred_diff = np.mean(p_mut, axis=0) - np.mean(p_wt, axis=0)
                top100 = np.argsort(-np.abs(true_diff))[:100]
                if np.std(pred_diff[top100]) > 1e-8 and np.std(true_diff[top100]) > 1e-8:
                    r = float(pearsonr(pred_diff[top100], true_diff[top100])[0])
                    s = float(spearmanr(pred_diff[top100], true_diff[top100])[0])
                    diff_pccs.append(r)
                    diff_sps.append(s)
                    moa = str(moa_map.get(d, ""))
                    if any(k in moa for k in ("MAPK", "PI3K", "MTOR", "EGFR", "RAS", "TK")):
                        targeted_pccs.append(r)

            rows.append(
                {
                    "split": sp_key,
                    "driver": drv.replace("has_", ""),
                    "n_mut_lines": len(mut_cts),
                    "n_wt_lines": len(wt_cts),
                    "mut_lines": ",".join(mut_cts),
                    "wt_lines": ",".join(wt_cts),
                    "n_drugs": len(diff_pccs),
                    "top100_diff_pcc_mean": float(np.mean(diff_pccs)) if diff_pccs else np.nan,
                    "top100_diff_sp_mean": float(np.mean(diff_sps)) if diff_sps else np.nan,
                    "targeted_kinase_diff_pcc": float(np.mean(targeted_pccs)) if targeted_pccs else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main():
    print("[Analyze] Loading Tahoe-100M plate3 h5ad...", flush=True)
    adata = sc.read_h5ad(H5AD_PATH)
    per_group = load_per_group_tables()
    print(f"[Analyze] Loaded per-group tables for: {list(per_group.keys())}", flush=True)

    # Map drug -> moa_fine, cell_type -> organ & drivers
    drug_moa = adata.obs.loc[adata.obs["control"] == 0, ["condition", "moa_fine"]].drop_duplicates("condition").set_index("condition")["moa_fine"].to_dict()

    # 1. Manifold gating analysis across all 17 unseen OOD cell lines
    df_man = analyze_manifold_gating(adata)
    # Attach per-cell-line summary metrics for each model from JSON ood_by_ct (covers Naive Additive too!)
    for label, subdir, pat in MODELS:
        m_r2, m_mse, m_pr, m_en, m_var = {}, {}, {}, {}, {}
        for sp_key in ORGAN_SPLITS:
            jp = RES_ROOT / subdir / f"{pat.format(sp=sp_key)}.json"
            if not jp.exists():
                continue
            d = json.loads(jp.read_text(encoding="utf-8"))
            for ct, stats in d.get("ood_by_ct", {}).items():
                m_r2[ct] = stats.get("r2score_de", np.nan)
                m_mse[ct] = stats.get("mse_de", np.nan)
                m_pr[ct] = stats.get("pearson_delta_de", np.nan)
                m_var[ct] = stats.get("var_ratio_all_med", np.nan)
        tag = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
        df_man[f"{tag}_r2de"] = df_man["cell_type"].map(m_r2)
        df_man[f"{tag}_msede"] = df_man["cell_type"].map(m_mse)
        df_man[f"{tag}_prdde"] = df_man["cell_type"].map(m_pr)

    df_man = df_man.sort_values("d_cos_cell_mean").reset_index(drop=True)
    df_man.to_csv(RES_ROOT / "tahoe_manifold_gating_by_cellline.csv", index=False)

    # 2. MOA-stratified comparison across models
    moa_rows = []
    for label, df in per_group.items():
        df = df.copy()
        df["moa_fine"] = df["drug"].map(drug_moa).fillna("unclear")
        for moa, sub in df.groupby("moa_fine"):
            if len(sub) < 15:
                continue
            moa_rows.append(
                {
                    "moa_fine": moa,
                    "method": label,
                    "n_groups": len(sub),
                    "r2score": float(sub["r2score"].mean()),
                    "r2score_de": float(sub["r2score_de"].mean()),
                    "mse_de": float(sub["mse_de"].mean()),
                    "pearson_delta_de": float(sub["pearson_delta_de"].mean()),
                    "spearman_delta_de": float(sub["spearman_delta_de"].mean()),
                    "energy_de": float(sub["energy_de"].mean()),
                    "var_ratio_all": float(sub["var_ratio_all"].median()),
                }
            )
    df_moa = pd.DataFrame(moa_rows)
    df_moa.to_csv(RES_ROOT / "tahoe_moa_breakdown.csv", index=False)

    # 3. Driver-mutation differential specificity (Mut - WT on same OOD organ split)
    df_drv = compute_driver_differential_specificity(adata)
    df_drv.to_csv(RES_ROOT / "tahoe_driver_specificity.csv", index=False)

    # Render clean Markdown summary
    md = [
        "# Tahoe-100M Plate 3 Specialized Biological & Mechanistic Analyses",
        "",
        "## 1. Multi-Organ Manifold Distance (`d_cos`) vs CellDrift Gating `α(e0)` Across All 17 Unseen Cell Lines",
        "",
    ]
    if len(df_man) > 2:
        sp_alpha = spearmanr(df_man["d_cos_cell_mean"], df_man["alpha_mean"])[0]
        md.append(f"- Spearman(`d_cos`, `alpha_mean`) = **{sp_alpha:+.3f}** (monotonic unsupervised attenuation for distant organ lineages).")
        if "crisp_strict_msede" in df_man.columns and "celldrift_msede" in df_man.columns:
            valid = df_man.dropna(subset=["crisp_strict_msede", "celldrift_msede"])
            if len(valid) >= 4:
                md.append(
                    f"- Mean `MSE_de` across all 17 unseen organ cell lines: **CellDrift = {valid['celldrift_msede'].mean():.4f}** "
                    f"vs CRISP (Strict) = {valid['crisp_strict_msede'].mean():.4f} "
                    f"vs CellFlow = {valid.get('cellflow_msede', pd.Series([np.nan])).mean():.4f} "
                    f"vs ChemCPA = {valid.get('chemcpa_msede', pd.Series([np.nan])).mean():.4f}."
                )
        md.append("")
        md.append("| Organ | Cell Line | `d_cos` | `α(e0)` | CellDrift R²_de / MSE_de | CellFlow R²_de / MSE_de | CRISP R²_de / MSE_de | ChemCPA R²_de / MSE_de | NaiveAdd R²_de / MSE_de |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in df_man.iterrows():
            def pair(pfx):
                a, b = r.get(f"{pfx}_r2de", np.nan), r.get(f"{pfx}_msede", np.nan)
                if pd.isna(a) or pd.isna(b):
                    return "—"
                return f"{a:.3f} / {b:.4f}"
            md.append(
                f"| {r['organ']} | `{r['cell_type']}` | {r['d_cos_cell_mean']:.4f} | {r['alpha_mean']:.3f} | "
                f"{pair('celldrift')} | {pair('cellflow')} | {pair('crisp_strict')} | {pair('chemcpa')} | {pair('naive_additive')} |"
            )
        md.append("")

    md.append("## 2. Driver-Mutation Differential Specificity (`Δ_mutant - Δ_wildtype` on Unseen OOD Cell Lines)")
    md.append("")
    md.append("Evaluates whether CellDrift predicts the *sign and relative magnitude* of transcriptional divergence between driver-mutant and wild-type unseen cell lines treated with the exact same drug (note: `Naive Additive` predicts identically 0 difference across all cell lines).")
    md.append("")
    if not df_drv.empty:
        md.append("| Split | Driver | #Mut / #WT | #Drugs | Top-100 Diff PCC ↑ | Top-100 Diff Sp ↑ | Targeted Kinase/MAPK/PI3K Diff PCC ↑ |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        for _, r in df_drv.iterrows():
            md.append(
                f"| `{r['split']}` | **{r['driver']}** | {int(r['n_mut_lines'])} / {int(r['n_wt_lines'])} | {int(r['n_drugs'])} | "
                f"{r['top100_diff_pcc_mean']:+.4f} | {r['top100_diff_sp_mean']:+.4f} | {r['targeted_kinase_diff_pcc']:+.4f} |"
            )
        md.append("")

    md.append("## 3. Mechanism-of-Action (`moa_fine`) Stratified OOD Performance (3-Organ Pool)")
    md.append("")
    if not df_moa.empty:
        top_moas = (
            df_moa[df_moa["method"] == "CellDrift"]
            .sort_values("n_groups", ascending=False)["moa_fine"]
            .tolist()[:12]
        )
        piv_r2 = df_moa.pivot(index="moa_fine", columns="method", values="r2score_de")
        piv_mse = df_moa.pivot(index="moa_fine", columns="method", values="mse_de")
        piv_en = df_moa.pivot(index="moa_fine", columns="method", values="energy_de")
        cols = [m for m in ("CellDrift", "CellFlow", "CRISP (Strict)", "ChemCPA", "Squidiff", "scDFM") if m in piv_r2.columns]
        md.append("### R²_de50 ↑ / MSE_de ↓ by Drug MOA")
        md.append("")
        md.append("| MOA (`moa_fine`) | " + " | ".join(cols) + " |")
        md.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for moa in top_moas:
            vals = []
            for c in cols:
                r2v = piv_r2.loc[moa, c] if (moa in piv_r2.index and c in piv_r2.columns) else np.nan
                msv = piv_mse.loc[moa, c] if (moa in piv_mse.index and c in piv_mse.columns) else np.nan
                vals.append("—" if pd.isna(r2v) else f"{r2v:.3f} / {msv:.4f}")
            md.append(f"| {moa} | " + " | ".join(vals) + " |")
        md.append("")

        md.append("### Energy Distance ↓ by Drug MOA")
        md.append("")
        md.append("| MOA (`moa_fine`) | " + " | ".join(cols) + " |")
        md.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for moa in top_moas:
            vals = []
            for c in cols:
                ev = piv_en.loc[moa, c] if (moa in piv_en.index and c in piv_en.columns) else np.nan
                vals.append("—" if pd.isna(ev) else f"{ev:.3f}")
            md.append(f"| {moa} | " + " | ".join(vals) + " |")
        md.append("")

    out_md = RES_ROOT / "tahoe_specialized_analyses.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Analyze] Saved specialized report -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
