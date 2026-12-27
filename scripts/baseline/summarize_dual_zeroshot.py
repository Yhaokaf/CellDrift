#!/usr/bin/env python3
"""Aggregate SciPlex3 Dual Zero-Shot (`split_drugs`, `split_drugs2`, `split_drugs3`) results by regime."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

SPLITS = (
    ("split_drugs", "MCF7 + 9 unseen drugs"),
    ("split_drugs2", "A549 + 9 unseen drugs"),
    ("split_drugs3", "K562 + 9 unseen drugs"),
)

REGIMES = (
    ("unseen_ct_unseen_drug", "Dual Zero-Shot (Unseen CT + Unseen Drug)"),
    ("seen_ct_unseen_drug", "Unseen Drug (Seen CT + Unseen Drug)"),
    ("unseen_ct_seen_drug", "Unseen CT (Unseen CT + Seen Drug)"),
)

METRICS = (
    "r2score",
    "r2score_de",
    "pearson_de",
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
    for sp, _ in SPLITS:
        if f"_{sp}_" in stem:
            return sp
    return None


def main():
    ap = argparse.ArgumentParser(description="Summarize SciPlex3 Dual Zero-Shot results.")
    ap.add_argument("--root", default="/home1/lihx/CellDrift/results/dual_zeroshot")
    args = ap.parse_args()
    root = Path(args.root)

    # grouped[split][method] = data
    grouped: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for p in sorted(root.rglob("*.json")):
        if p.name.startswith("dual_zeroshot_"):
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
    rows: List[Dict] = []
    md_lines = [
        "# SciPlex3 Dual Zero-Shot Benchmark (`split_drugs` / `split_drugs2` / `split_drugs3`)",
        "",
        "Each split holds out 1 entire cell line AND 9 classic OOD drugs (`Alvespimycin`, `Belinostat`, `Dacinostat`, `Flavopiridol`, `Givinostat`, `Hesperadin`, `Quisinostat`, `TAK-901`, `Tanespimycin`).",
        "Note: CellOT trains one independent OT network per seen drug and therefore cannot infer unseen drugs.",
        "",
    ]

    for reg_key, reg_title in REGIMES:
        md_lines.append(f"## 3-Split Macro Average — {reg_title}")
        md_lines.append("")
        md_lines.append("| Method | Splits | R² ↑ | R²_de50 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var | Up25 PrΔ ↑ | Up25 Sp ↑ |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for m in all_methods:
            sp_dicts = []
            up25_pd, up25_sp = [], []
            for sp, _ in SPLITS:
                rec = grouped.get(sp, {}).get(m)
                if not rec:
                    continue
                reg_m = rec.get("ood_by_regime", {}).get(reg_key)
                if reg_m:
                    sp_dicts.append(reg_m)
                up_reg = (
                    rec.get("clean_deg_audit", {})
                    .get("protocols", {})
                    .get("upreg_25", {})
                    .get("by_regime", {})
                    .get(reg_key)
                )
                if up_reg:
                    up25_pd.append(up_reg["p_d_de"])
                    up25_sp.append(up_reg["sp_d_de"])
            if not sp_dicts:
                continue
            avg = {k: float(np.mean([d[k] for d in sp_dicts if k in d])) for k in METRICS}
            up_pd_v = float(np.mean(up25_pd)) if up25_pd else float("nan")
            up_sp_v = float(np.mean(up25_sp)) if up25_sp else float("nan")
            rows.append(
                {
                    "regime": reg_key,
                    "method": m,
                    "n_splits": len(sp_dicts),
                    **avg,
                    "up25_p_d_de": up_pd_v,
                    "up25_sp_d_de": up_sp_v,
                }
            )
            def _f(v, fmt=".4f"):
                return "—" if np.isnan(v) else f"{v:{fmt}}"
            md_lines.append(
                f"| {m} | {len(sp_dicts)}/3 | {_f(avg['r2score'])} | {_f(avg['r2score_de'])} | "
                f"{_f(avg['pearson_de'])} | {_f(avg['mse_de'])} | {_f(avg['pearson_delta_de'])} | "
                f"{_f(avg['spearman_delta_de'])} | {_f(avg['sign_acc_de'], '.3f')} | "
                f"{_f(avg['sinkhorn_de'], '.2f')} | {_f(avg['energy_de'], '.3f')} | "
                f"{_f(avg['var_ratio_all_med'], '.2f')} | {_f(up_pd_v)} | {_f(up_sp_v)} |"
            )
        md_lines.append("")

    pd.DataFrame(rows).to_csv(root / "dual_zeroshot_summary.csv", index=False)
    (root / "dual_zeroshot_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {root / 'dual_zeroshot_summary.md'}", flush=True)


if __name__ == "__main__":
    main()

