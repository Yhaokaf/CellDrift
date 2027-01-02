#!/usr/bin/env python3
"""Section 14 Zero-Retraining Flow Post-Hoc & Population-vs-Cell-Level Single-Cell Diagnostics.

Evaluates on identical frozen CellDrift checkpoints (no Flow retraining):
  - Anchor-Only: Original Cell-Level Gate, Original Pop-Level Gate, Calibrated Pop-Level Gate
  - Original Flow (with drift after ReLU)
  - Flow + Residual Centering
  - Flow + Exact-Mean Recalibration
  - Flow + Nonnegative Simplex Projection
  - Calibrated Gate + Flow + Exact-Mean Recalibration / Simplex Projection
Reports: MSE_DE50, MSE_All, Energy Distance, Sinkhorn, SC std ratio, Cov Frobenius error, max mean drift.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate_reliability_gate import run_flow_postproc_and_sc_diagnostics  # noqa: E402

PRED_DIR = ROOT / "outputs" / "section7_reliability" / "predictions"
OUT_TABLES = ROOT / "results" / "section7_reliability" / "tables"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--per-group-parquet", default="", help="Optional per_group parquet providing calibrated alpha.")
    ap.add_argument("--cal-method", default="A3_dual_distance")
    ap.add_argument("--max-groups", type=int, default=600)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    alpha_map = None
    if args.per_group_parquet and Path(args.per_group_parquet).exists():
        df_pg = pd.read_parquet(args.per_group_parquet)
        col = f"alpha_{args.cal_method}"
        if col in df_pg.columns:
            alpha_map = dict(zip(df_pg["comb"].astype(str), df_pg[col].to_numpy(dtype=float)))

    df = run_flow_postproc_and_sc_diagnostics(
        dataset=args.dataset,
        split_key=args.split,
        seed=args.seed,
        device=torch.device(args.device if torch.cuda.is_available() else "cpu"),
        alpha_by_group=alpha_map,
        max_groups_sc=args.max_groups,
    )
    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)
    print(f"\n=== Section 14 Flow Post-Hoc & Single-Cell Diagnostics [{args.dataset}:{args.split} s{args.seed}] ===")
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
