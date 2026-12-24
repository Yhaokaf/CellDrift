#!/usr/bin/env python3
"""Aggregate multi-seed CellDrift run JSONs into a clean 6-split mean +/- std summary table."""

import argparse
import os

import numpy as np

from celldrift.utils import load_json, save_json

SPLITS = [
    ("neurips", "split", "Myeloid + Treg"),
    ("neurips", "split2", "B + CD4+ T"),
    ("neurips", "split3", "NK + CD8+ T"),
    ("sciplex3", "split", "A549"),
    ("sciplex3", "split2", "K562"),
    ("sciplex3", "split3", "MCF7"),
]

SEEDS = (1327, 42, 2025)
METRICS = ("r2score", "r2score_de", "mse_de", "pearson_delta_de", "sign_acc_de", "var_ratio_all_med", "sinkhorn_de", "energy_de")


def main():
    ap = argparse.ArgumentParser(description="Summarize multi-seed CellDrift runs.")
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--out", default="results/summary_6split_3seed.json")
    args = ap.parse_args()

    summary = {}
    print("| Split | OOD Cell Types | R² | R²_de | MSE_de | Pearson-Δ_de | Sinkhorn | Energy | SC Var Ratio |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")

    for ds, sp, desc in SPLITS:
        runs = []
        for s in SEEDS:
            p = os.path.join(args.runs_dir, "celldrift_%s_%s_s%d.json" % (ds, sp, s))
            if os.path.exists(p):
                runs.append(load_json(p))
        if not runs:
            continue
        key = "%s_%s" % (ds, sp)
        stats = {}
        for m in METRICS:
            vals = [r["ood"][m] for r in runs]
            stats[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n_seeds": len(vals)}
        summary[key] = {"ood_cell_types": desc, "metrics": stats}
        print(
            "| `%s` | %s | %.4f | %.4f | %.4f | %.4f ± %.4f | %.2f ± %.2f | %.3f | %.2f |"
            % (
                key,
                desc,
                stats["r2score"]["mean"],
                stats["r2score_de"]["mean"],
                stats["mse_de"]["mean"],
                stats["pearson_delta_de"]["mean"], stats["pearson_delta_de"]["std"],
                stats["sinkhorn_de"]["mean"], stats["sinkhorn_de"]["std"],
                stats["energy_de"]["mean"],
                stats["var_ratio_all_med"]["mean"],
            )
        )

    save_json(summary, args.out)
    print("\nWrote aggregated summary to %s" % args.out)


if __name__ == "__main__":
    main()
