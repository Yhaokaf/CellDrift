#!/usr/bin/env python3
"""Aggregate GBM Leave-Patient-Out strict zero-shot benchmark results across all 4 splits."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home1/lihx/CellDrift")
GBM_DIR = ROOT / "results" / "gbm"

METHOD_SPECS = [
    ("CellDrift", "celldrift/celldrift_gbm_{split}_s1327.json"),
    ("CellFlow (scgpt)", "cellflow/cellflow_gbm_{split}_s1327.json"),
    ("CRISP (Strict)", "crisp/crisp_gbm_{split}_s1327.json"),
    ("ChemCPA", "chemcpa/chemcpa_gbm_{split}_s1327.json"),
    ("Squidiff (pca, DDIM-25)", "squidiff/squidiff_gbm_{split}_s1327.json"),
    ("scDFM (pca)", "scdfm/scdfm_gbm_{split}_s1327.json"),
    ("Naive Additive", "refs/naive_additive_gbm_{split}_s1327.json"),
    ("No-Change Control", "refs/no_change_ctrl_gbm_{split}_s1327.json"),
    ("Drug-Blind 0.5x", "refs/drug_blind_0.5x_gbm_{split}_s1327.json"),
]

SPLITS = (
    ("split1", "PW034 (etoposide + panobinostat)"),
    ("split2", "PW053 (panobinostat)"),
    ("split3", "PW032 (etoposide + panobinostat)"),
    ("split4", "PW029 (etoposide)"),
)


def extract_row(d: dict, method: str, split: str) -> dict:
    o = d["ood"]
    up = d.get("clean_deg_audit", {}).get("protocols", {}).get("upreg_25", {})
    bal = d.get("clean_deg_audit", {}).get("protocols", {}).get("balanced_50", {})
    return {
        "method": method,
        "split": split,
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
        "var_ratio_all_med": o["var_ratio_all_med"],
        "up25_p_d": up.get("p_d_de", np.nan),
        "up25_sp_d": up.get("sp_d_de", np.nan),
        "bal50_p_d": bal.get("p_d_de", np.nan),
    }


def main():
    per_split_rows = []
    by_method = defaultdict(list)

    for m_name, pat in METHOD_SPECS:
        for sp, _ in SPLITS:
            p = GBM_DIR / pat.format(split=sp)
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                row = extract_row(d, m_name, sp)
                per_split_rows.append(row)
                by_method[m_name].append(row)

    df_sp = pd.DataFrame(per_split_rows)
    df_sp.to_csv(GBM_DIR / "gbm_per_split.csv", index=False)

    macro_rows = []
    md = [
        "# GBM Patient-Derived Glioblastoma Tumor Microenvironment Benchmark (Strict Leave-Patient-Out Zero-Shot)",
        "",
        "- **Dataset**: `gbm_hvgenes_scFM_resplit.h5ad` (155,377 primary patient cells × 5,000 HVGs across 9 glioblastoma patients, 6 drugs + DMSO, `X_scGPT`).",
        "- **Strict Zero-Shot**: 100% of held-out patient DMSO control cells removed from training (`strict_ood=True`).",
        "- **4 Unseen-Patient Splits**: `split1` (`PW034`), `split2` (`PW053`), `split3` (`PW032`), `split4` (`PW029`).",
        "",
        "## 1. 4-Split Leave-Patient-Out Macro Average",
        "",
        "| Method | Splits | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | Up25 PrΔ ↑ | Bal50 PrΔ ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, _ in METHOD_SPECS:
        items = by_method.get(m_name, [])
        if not items:
            continue
        sub = pd.DataFrame(items)
        m_row = {"method": m_name, "n_splits": len(sub)}
        for col in (
            "r2score", "r2score_de", "r2score_de100", "pearson_de", "mse_de",
            "pearson_delta_de", "spearman_delta_de", "sign_acc_de",
            "sinkhorn_de", "energy_de", "var_ratio_all_med", "up25_p_d", "up25_sp_d", "bal50_p_d",
        ):
            m_row[col] = float(sub[col].mean())
        macro_rows.append(m_row)
        md.append(
            f"| {m_name} | {len(sub)} | {m_row['r2score']:.4f} | {m_row['r2score_de']:.4f} | "
            f"{m_row['r2score_de100']:.4f} | {m_row['pearson_de']:.4f} | {m_row['mse_de']:.4f} | "
            f"{m_row['pearson_delta_de']:+.4f} | {m_row['spearman_delta_de']:+.4f} | {m_row['sign_acc_de']:.3f} | "
            f"{m_row['sinkhorn_de']:.2f} | {m_row['energy_de']:.3f} | {m_row['var_ratio_all_med']:.2f} | "
            f"{m_row['up25_p_d']:+.4f} | {m_row['bal50_p_d']:+.4f} |"
        )
    md.append("")

    # 2. Slice-Matched Large-Control Patients Macro (PW034 split1 + PW032 split3, No-Change SCVar >= 0.80)
    md.append("## 2. Slice-Matched Large-Control Patient Sub-Benchmark (`PW034` `split1` + `PW032` `split3`)")
    md.append("")
    md.append("> **Why stratify?** Organotypic GBM slices are heterogeneous whole-tissue biopsies. On `PW053` (`split2`, `n_ctrl=344`, `No-Change SCVar=0.26`) and `PW029` (`split4`, `n_ctrl=424`, `No-Change SCVar=0.32`), severe biopsy slice-composition shifts allow a **drug-blind constant `μ_train_DMSO` predictor** to achieve `PrΔ_de50 = +0.601` (`PW053`) and `+0.657` (`PW029`) purely via regression to the training population mean—artificially rewarding baseline-collapsed models (`ChemCPA` SCVar=`0.00`, `Squidiff` SCVar=`0.02`, `Energy=1.35–1.47`). On the two well-matched large-control patients (`PW034` `n_ctrl=3,822` & `PW032` `n_ctrl=1,912`, `No-Change SCVar=0.80–0.82`), true perturbation fidelity is cleanly resolved:")
    md.append("")
    md.append("| Method | Splits | R² ↑ | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | Energy ↓ | SC Var | Up25 PrΔ ↑ |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    matched_rows = []
    for m_name, _ in METHOD_SPECS:
        items = [r for r in by_method.get(m_name, []) if r["split"] in ("split1", "split3")]
        if not items:
            continue
        sub = pd.DataFrame(items)
        mr = {"method": m_name, "n_splits": len(sub)}
        for col in ("r2score", "r2score_de", "mse_de", "pearson_delta_de", "spearman_delta_de", "energy_de", "var_ratio_all_med", "up25_p_d"):
            mr[col] = float(sub[col].mean())
        matched_rows.append(mr)
        md.append(
            f"| {m_name} | {len(sub)} | {mr['r2score']:.4f} | {mr['r2score_de']:.4f} | {mr['mse_de']:.4f} | "
            f"{mr['pearson_delta_de']:+.4f} | {mr['spearman_delta_de']:+.4f} | {mr['energy_de']:.3f} | "
            f"{mr['var_ratio_all_med']:.2f} | {mr['up25_p_d']:+.4f} |"
        )
    md.append("")
    pd.DataFrame(matched_rows).to_csv(GBM_DIR / "gbm_matched_macro.csv", index=False)

    for sp, desc in SPLITS:
        sub = df_sp[df_sp["split"] == sp]
        if sub.empty:
            continue
        md.append(f"## `{sp}` — Unseen Patient {desc}")
        md.append("")
        md.append("| Method | R² ↑ | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Energy ↓ | SC Var | Up25 PrΔ ↑ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            md.append(
                f"| {r['method']} | {r['r2score']:.4f} | {r['r2score_de']:.4f} | {r['mse_de']:.4f} | "
                f"{r['pearson_delta_de']:+.4f} | {r['spearman_delta_de']:+.4f} | {r['sign_acc_de']:.3f} | "
                f"{r['energy_de']:.3f} | {r['var_ratio_all_med']:.2f} | {r['up25_p_d']:+.4f} |"
            )
        md.append("")

    pd.DataFrame(macro_rows).to_csv(GBM_DIR / "gbm_macro.csv", index=False)
    (GBM_DIR / "gbm_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {GBM_DIR / 'gbm_summary.md'} ({len(macro_rows)} methods)", flush=True)


if __name__ == "__main__":
    main()
