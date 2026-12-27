#!/usr/bin/env python3
"""Aggregate CellDrift component ablation JSONs into Markdown & CSV tables."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home1/lihx/CellDrift")
ABL_DIR = ROOT / "results" / "ablations"

VARIANT_ORDER = (
    "full",
    "wo_manifold_gate",
    "wo_subspace_flow",
    "wo_exact_mean",
    "wo_scfm_pca",
    "wo_cell_spec_branch",
    "wo_two_stage",
)

VARIANT_LABELS = {
    "full": "CellDrift (Full)",
    "wo_manifold_gate": "w/o Manifold Gate (τ=0)",
    "wo_subspace_flow": "w/o Subspace Flow",
    "wo_exact_mean": "w/o Exact-Mean Transport",
    "wo_scfm_pca": "w/o scGPT (Train-Only PCA)",
    "wo_cell_spec_branch": "w/o Cell-Specific FiLM",
    "wo_two_stage": "w/o Two-Stage Warmup",
}

DATASET_ORDER = ("neurips", "sciplex3", "tahoe_plate3", "gbm")


def main():
    recs = defaultdict(lambda: defaultdict(list))
    all_rows = []

    for p in sorted(ABL_DIR.glob("ablation_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        var = d["variant"]
        ds = d["dataset"]
        sp = d["split"]
        o = d["ood"]
        up = d.get("clean_deg_audit", {}).get("protocols", {}).get("upreg_25", {})
        bal = d.get("clean_deg_audit", {}).get("protocols", {}).get("balanced_50", {})
        row = {
            "dataset": ds,
            "split": sp,
            "variant": var,
            "method": VARIANT_LABELS.get(var, var),
            "r2score": o["r2score"],
            "r2score_de": o["r2score_de"],
            "r2score_de100": o.get("r2score_de100", np.nan),
            "pearson_de": o["pearson_de"],
            "mse_de": o["mse_de"],
            "pearson_delta_de": o["pearson_delta_de"],
            "spearman_delta_de": o.get("spearman_delta_de", np.nan),
            "sign_acc_de": o["sign_acc_de"],
            "sinkhorn_de": o["sinkhorn_de"],
            "energy_de": o["energy_de"],
            "sc_var": o["var_ratio_all_med"],
            "up25_p_d": up.get("p_d_de", np.nan),
            "up25_sp_d": up.get("sp_d_de", np.nan),
            "bal50_p_d": bal.get("p_d_de", np.nan),
        }
        all_rows.append(row)
        recs[ds][var].append(row)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(ABL_DIR / "ablation_per_split.csv", index=False)

    md = ["# CellDrift Core Component Ablation Study", ""]
    macro_rows = []
    for ds in DATASET_ORDER:
        if ds not in recs:
            continue
        md.append(f"## `{ds}` (Macro Average Across Evaluated Splits)")
        md.append("")
        md.append("| Variant | Splits | R² ↑ | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | Up25 PrΔ ↑ | Bal50 PrΔ ↑ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for var in VARIANT_ORDER:
            items = recs[ds].get(var, [])
            if not items:
                continue
            sub = pd.DataFrame(items)
            m_row = {
                "dataset": ds,
                "variant": var,
                "method": VARIANT_LABELS[var],
                "n_splits": len(sub),
            }
            for col in ("r2score", "r2score_de", "mse_de", "pearson_delta_de", "spearman_delta_de", "sinkhorn_de", "energy_de", "sc_var", "up25_p_d", "bal50_p_d"):
                m_row[col] = float(sub[col].mean())
            macro_rows.append(m_row)
            md.append(
                f"| {m_row['method']} | {len(sub)} | {m_row['r2score']:.4f} | {m_row['r2score_de']:.4f} | "
                f"{m_row['mse_de']:.4f} | {m_row['pearson_delta_de']:.4f} | {m_row['spearman_delta_de']:.4f} | "
                f"{m_row['sinkhorn_de']:.2f} | {m_row['energy_de']:.3f} | {m_row['sc_var']:.2f} | "
                f"{m_row['up25_p_d']:+.4f} | {m_row['bal50_p_d']:+.4f} |"
            )
        md.append("")

    # Also add distant-lineage spotlight (Myeloid in neurips:split, HepG2-C3A in tahoe:split2)
    md.append("## Distant-Lineage Spotlight (`Myeloid` in `neurips:split` & `HepG2-C3A` in `tahoe_plate3:split2`)")
    md.append("")
    md.append("| Variant | NeurIPS Myeloid R²_de / MSE_de / PrΔ_de | Tahoe HepG2-C3A R²_de / MSE_de / PrΔ_de |")
    md.append("|---|---:|---:|")
    for var in VARIANT_ORDER:
        p_n = ABL_DIR / f"ablation_{var}_neurips_split_s1327.json"
        p_t = ABL_DIR / f"ablation_{var}_tahoe_plate3_split2_s1327.json"
        s_n, s_t = "—", "—"
        if p_n.exists():
            ct_d = json.loads(p_n.read_text()).get("ood_by_ct", {}).get("Myeloid cells")
            if ct_d:
                s_n = f"{ct_d['r2score_de']:.3f} / {ct_d['mse_de']:.3f} / {ct_d['pearson_delta_de']:.3f}"
        if p_t.exists():
            ct_d = json.loads(p_t.read_text()).get("ood_by_ct", {}).get("HepG2-C3A")
            if ct_d:
                s_t = f"{ct_d['r2score_de']:.3f} / {ct_d['mse_de']:.3f} / {ct_d['pearson_delta_de']:.3f}"
        md.append(f"| {VARIANT_LABELS[var]} | {s_n} | {s_t} |")
    md.append("")

    pd.DataFrame(macro_rows).to_csv(ABL_DIR / "ablation_macro.csv", index=False)
    (ABL_DIR / "ablation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {ABL_DIR / 'ablation_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
