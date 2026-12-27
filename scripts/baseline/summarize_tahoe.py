#!/usr/bin/env python3
"""Aggregate Tahoe-100M Plate 3 Strict Leave-Organ-Out & Cross-Organ Dual Zero-Shot results."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ORGAN_SPLITS = (
    ("split", "Breast + CNS/Brain (4 lines)"),
    ("split2", "Pancreas + Liver (9 lines)"),
    ("split3", "Skin / Melanoma (4 lines)"),
)

DUAL_REGIMES = (
    ("unseen_ct_unseen_drug", "Dual Zero-Shot (Unseen Organ Skin + 12 Unseen Drugs)"),
    ("seen_ct_unseen_drug", "Unseen Drug (Seen Organs + 12 Unseen Drugs)"),
    ("unseen_ct_seen_drug", "Unseen Organ (Unseen Organ Skin + 79 Seen Drugs)"),
)

METRICS = (
    "r2score",
    "r2score_de",
    "r2score_de100",
    "pearson_de",
    "pearson_de100",
    "mse_de",
    "pearson_delta_de",
    "spearman_delta_de",
    "sign_acc_de",
    "sinkhorn_de",
    "energy_de",
    "var_ratio_all_med",
)

METHOD_ORDER = (
    "No-Change Control",
    "Drug-Blind 0.5x",
    "Naive Additive",
    "ChemCPA",
    "Squidiff",
    "scDFM",
    "CRISP (Strict)",
    "CellFlow",
    "CellDrift",
)


def sort_key(m: str):
    for i, pref in enumerate(METHOD_ORDER):
        if m == pref or m.startswith(pref):
            return (i, m)
    return (len(METHOD_ORDER), m)


def infer_split(stem: str) -> str | None:
    for sp in ("split_drugs", "split2", "split3", "split"):
        if f"_{sp}_" in stem:
            return sp
    return None


def fmt(v: float, f: str = ".4f") -> str:
    return "—" if np.isnan(v) else f"{v:{f}}"


def main():
    ap = argparse.ArgumentParser(description="Summarize Tahoe-100M Plate 3 results.")
    ap.add_argument("--root", default="/home1/lihx/CellDrift/results/tahoe_plate3")
    args = ap.parse_args()
    root = Path(args.root)

    grouped: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for p in sorted(root.rglob("*.json")):
        if p.name.startswith("tahoe_"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "ood" not in d:
            continue
        sp = d.get("split") or infer_split(p.stem)
        if not sp:
            continue
        method = str(d.get("method") or ("CellDrift" if p.stem.startswith("celldrift_") else p.parent.name))
        grouped[sp][method] = d

    all_methods = sorted({m for sp_d in grouped.values() for m in sp_d.keys()}, key=sort_key)
    md = [
        "# Tahoe-100M Plate 3 Cross-Organ Strict Zero-Shot Benchmark",
        "",
        "- **Dataset**: Tahoe-100M `plate3` (5.0 μM; 321,117 cells × 5,000 HVGs; 44 cancer cell lines across 12 organs; 91 drugs + DMSO; official 512-d `wanglab/scGPT-human` embeddings; 191-d RDKit 2D descriptors).",
        "- **Protocol**: 100% strict zero-shot (zero OOD organ control cells in training, scalers, or PCA; seed `1327`).",
        "",
        "## 1. 3-Split Strict Leave-Organ-Out Macro Average (`Breast+CNS/Brain`, `Pancreas+Liver`, `Skin`)",
        "",
        "| Method | Splits | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | PCC_de100 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | Up25 PrΔ ↑ | Up25 Sp ↑ | Bal50 PrΔ ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    macro_rows = []
    for m in all_methods:
        recs = [grouped[sp][m] for sp, _ in ORGAN_SPLITS if m in grouped.get(sp, {})]
        if not recs:
            continue
        avg = {k: float(np.mean([r["ood"][k] for r in recs if k in r["ood"]])) for k in METRICS}
        up_pr = [r["clean_deg_audit"]["protocols"]["upreg_25"]["p_d_de"] for r in recs if r.get("clean_deg_audit", {}).get("protocols", {}).get("upreg_25")]
        up_sp = [r["clean_deg_audit"]["protocols"]["upreg_25"]["sp_d_de"] for r in recs if r.get("clean_deg_audit", {}).get("protocols", {}).get("upreg_25") and "sp_d_de" in r["clean_deg_audit"]["protocols"]["upreg_25"]]
        bal_pr = [r["clean_deg_audit"]["protocols"]["balanced_50"]["p_d_de"] for r in recs if r.get("clean_deg_audit", {}).get("protocols", {}).get("balanced_50")]
        u_pr = float(np.mean(up_pr)) if up_pr else float("nan")
        u_sp = float(np.mean(up_sp)) if up_sp else float("nan")
        b_pr = float(np.mean(bal_pr)) if bal_pr else float("nan")

        macro_rows.append({"method": m, "n_splits": len(recs), **avg, "up25_p_d": u_pr, "up25_sp_d": u_sp, "bal50_p_d": b_pr})
        md.append(
            f"| {m} | {len(recs)}/3 | {fmt(avg['r2score'])} | {fmt(avg['r2score_de'])} | {fmt(avg['r2score_de100'])} | "
            f"{fmt(avg['pearson_de'])} | {fmt(avg['pearson_de100'])} | {fmt(avg['mse_de'])} | "
            f"{fmt(avg['pearson_delta_de'])} | {fmt(avg['spearman_delta_de'])} | {fmt(avg['sign_acc_de'], '.3f')} | "
            f"{fmt(avg['sinkhorn_de'], '.2f')} | {fmt(avg['energy_de'], '.3f')} | {fmt(avg['var_ratio_all_med'], '.2f')} | "
            f"{fmt(u_pr)} | {fmt(u_sp)} | {fmt(b_pr)} |"
        )
    md.append("")

    # Per-split detail
    for sp, desc in ORGAN_SPLITS:
        if sp not in grouped:
            continue
        md.append(f"### `{sp}` — OOD: {desc}")
        md.append("")
        md.append("| Method | R² ↑ | R²_de50 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | Energy ↓ | SC Var | Up25 PrΔ ↑ | Up25 Sp ↑ | Bal50 PrΔ ↑ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in all_methods:
            r = grouped[sp].get(m)
            if not r:
                continue
            o = r["ood"]
            up = r.get("clean_deg_audit", {}).get("protocols", {}).get("upreg_25", {})
            bal = r.get("clean_deg_audit", {}).get("protocols", {}).get("balanced_50", {})
            md.append(
                f"| {m} | {fmt(o.get('r2score', float('nan')))} | {fmt(o.get('r2score_de', float('nan')))} | "
                f"{fmt(o.get('pearson_de', float('nan')))} | {fmt(o.get('mse_de', float('nan')))} | "
                f"{fmt(o.get('pearson_delta_de', float('nan')))} | {fmt(o.get('spearman_delta_de', float('nan')))} | "
                f"{fmt(o.get('energy_de', float('nan')), '.3f')} | {fmt(o.get('var_ratio_all_med', float('nan')), '.2f')} | "
                f"{fmt(up.get('p_d_de', float('nan')))} | {fmt(up.get('sp_d_de', float('nan')))} | {fmt(bal.get('p_d_de', float('nan')))} |"
            )
        md.append("")

    # Cross-Organ Dual Zero-Shot (`split_drugs`)
    if "split_drugs" in grouped:
        md.append("## 2. Cross-Organ Dual Zero-Shot (`split_drugs`: Unseen Organ `Skin` + 12 Unseen MOA-Stratified Drugs)")
        md.append("")
        dual_rows = []
        for reg_key, reg_title in DUAL_REGIMES:
            md.append(f"### {reg_title}")
            md.append("")
            md.append("| Method | R² ↑ | R²_de50 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Energy ↓ | SC Var | Up25 PrΔ ↑ | Up25 Sp ↑ |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in all_methods:
                r = grouped["split_drugs"].get(m)
                if not r:
                    continue
                rm = r.get("ood_by_regime", {}).get(reg_key)
                if not rm:
                    continue
                up_r = r.get("clean_deg_audit", {}).get("protocols", {}).get("upreg_25", {}).get("by_regime", {}).get(reg_key, {})
                dual_rows.append({"regime": reg_key, "method": m, **rm, "up25_p_d": up_r.get("p_d_de", float("nan")), "up25_sp_d": up_r.get("sp_d_de", float("nan"))})
                md.append(
                    f"| {m} | {fmt(rm.get('r2score', float('nan')))} | {fmt(rm.get('r2score_de', float('nan')))} | "
                    f"{fmt(rm.get('pearson_de', float('nan')))} | {fmt(rm.get('mse_de', float('nan')))} | "
                    f"{fmt(rm.get('pearson_delta_de', float('nan')))} | {fmt(rm.get('spearman_delta_de', float('nan')))} | "
                    f"{fmt(rm.get('sign_acc_de', float('nan')), '.3f')} | {fmt(rm.get('energy_de', float('nan')), '.3f')} | "
                    f"{fmt(rm.get('var_ratio_all_med', float('nan')), '.2f')} | "
                    f"{fmt(up_r.get('p_d_de', float('nan')))} | {fmt(up_r.get('sp_d_de', float('nan')))} |"
                )
            md.append("")
        pd.DataFrame(dual_rows).to_csv(root / "tahoe_dual_zeroshot.csv", index=False)

    pd.DataFrame(macro_rows).to_csv(root / "tahoe_organ_macro.csv", index=False)
    (root / "tahoe_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {root / 'tahoe_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
