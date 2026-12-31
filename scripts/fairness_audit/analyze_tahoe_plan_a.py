#!/usr/bin/env python3
"""Stratified Plan A Tahoe-100M Benchmark Analyzer.

Reads verified JSON + per-group CSV outputs under `results/baselines_native/` and produces
comprehensive Markdown + CSV reports covering:
  1. Overall & macro-averaged tables (all Section-7 fairness metrics)
  2. `tahoe_clean3`: per-plate (P3/P12/P6), per-organ (5 folds), driver-mutation & fine-MOA tables
  3. `tahoe_rep`: Within-Plate Unseen Organ (P6) vs Cross-Plate Replicate (P6->P14 seen) vs Cross-Plate Unseen Organ (P6->P14 unseen)
  4. `tahoe_crossplate`:
       - `split_newdrug`: P6 vs P14 separately, stratified by Bemis-Murcko scaffold (`shared` / `new` / `acyclic`)
       - `split_dual_f*`: True Dual Zero-Shot (unseen organ + unseen drug on P6/P14), Seen-Organ Unseen-Drug, Unseen-Organ Seen-Drug
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "scripts" / "baseline"), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from protocol import RESULTS  # noqa: E402
from common import resolve_data_paths  # noqa: E402
from audit_metrics import flatten_ood_row  # noqa: E402

FIVE_ORGAN_FOLDS = {
    "split": {"Breast", "CNS/Brain", "Uterus"},
    "split2": {"Pancreas", "Liver"},
    "split3": {"Skin", "Esophagus/Stomach"},
    "split4": {"Bowel"},
    "split5": {"Lung"},
    "split_dual_f1": {"Breast", "CNS/Brain", "Uterus"},
    "split_dual_f2": {"Pancreas", "Liver"},
    "split_dual_f3": {"Skin", "Esophagus/Stomach"},
}

METHOD_ORDER = [
    "celldrift",
    "cellflow",
    "crisp",
    "chemcpa",
    "prnet",
    "squidiff",
    "cellot",
    "scgen",
    "naive_additive",
    "no_change",
    "drug_blind",
]


def load_obs_meta(dataset: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load unique plate_cell_type metadata and drug metadata from dataset H5AD (obs only via h5ad)."""
    h5_p, _ = resolve_data_paths(dataset)
    adata = sc.read_h5ad(h5_p, backed="r")
    obs = adata.obs.copy()
    adata.file.close()
    ct_cols = [c for c in ("plate_cell_type", "plate", "plate_num", "cell_line", "organ", "has_KRAS", "has_BRAF", "has_TP53", "has_PIK3CA", "has_CDKN2A") if c in obs.columns]
    dr_cols = [c for c in ("condition", "moa_fine", "moa_broad", "scaffold_family", "human_approved") if c in obs.columns]
    ct_meta = obs[ct_cols].drop_duplicates(subset=["plate_cell_type"]).set_index("plate_cell_type") if "plate_cell_type" in ct_cols else pd.DataFrame()
    dr_meta = obs[dr_cols].drop_duplicates(subset=["condition"]).set_index("condition") if "condition" in dr_cols else pd.DataFrame()
    return ct_meta, dr_meta


def load_native_results(root: Path, dataset: str, seed: Optional[int] = None) -> List[Tuple[Dict, pd.DataFrame]]:
    recs = []
    for jp in sorted(root.glob("*/*.json")):
        if jp.parent.name.startswith("plan_a_") or jp.name.endswith((".split.json", ".meta.json")):
            continue
        item = json.loads(jp.read_text())
        if item.get("dataset") != dataset or "ood" not in item:
            continue
        if seed is not None and int(item.get("seed", -1)) != int(seed):
            continue
        pg_path = jp.with_name(jp.stem + "_ood_per_group.csv")
        if not pg_path.exists():
            continue
        pg = pd.read_csv(pg_path, keep_default_na=False, na_values=[""])
        recs.append((item, pg))
    return recs


def agg_pg(sub: pd.DataFrame) -> Dict[str, float]:
    if sub.empty:
        return {"n_groups": 0}
    out = {"n_groups": int(len(sub))}
    mean_cols = [
        ("r2_all", "r2score"),
        ("r2_all_raw", "r2score_raw"),
        ("r2_de50", "r2score_de"),
        ("r2_de50_raw", "r2score_de_raw"),
        ("r2_de100", "r2score_de100"),
        ("pcc_de50", "pearson_de"),
        ("mse_de50", "mse_de"),
        ("pr_delta_de50", "pearson_delta_de"),
        ("sp_delta_de50", "spearman_delta_de"),
        ("sign_acc_de50", "sign_acc_de"),
        ("sinkhorn_de50", "sinkhorn_de"),
        ("energy_de50", "energy_de"),
        ("cov_frob_err_de", "cov_frob_err_de"),
        ("gene_corr_mae_de", "gene_corr_mae_de"),
    ]
    for dst, src in mean_cols:
        if src in sub.columns:
            vals = pd.to_numeric(sub[src], errors="coerce")
            out[dst] = float(vals.mean())
    if "var_ratio_all" in sub.columns:
        out["sc_var"] = float(pd.to_numeric(sub["var_ratio_all"], errors="coerce").median())
    if "var_ratio_de" in sub.columns:
        out["sc_var_de"] = float(pd.to_numeric(sub["var_ratio_de"], errors="coerce").median())
    return out


def sort_by_method(df: pd.DataFrame, fam_col: str = "family") -> pd.DataFrame:
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    return df.assign(_r=df[fam_col].map(lambda x: rank.get(x, 99))).sort_values("_r").drop(columns="_r")


def fmt_md_table(df: pd.DataFrame, cols: List[Tuple[str, str, str]]) -> str:
    hdr = "| " + " | ".join(label for _, label, _ in cols) + " |"
    sep = "| " + " | ".join("---:" if fmt != "s" else "---" for _, _, fmt in cols) + " |"
    lines = [hdr, sep]
    for _, r in df.iterrows():
        cells = []
        for key, _, fmt in cols:
            v = r.get(key, np.nan)
            if fmt == "s":
                cells.append(str(v))
            elif pd.isna(v):
                cells.append("—")
            elif fmt == "d":
                cells.append(f"{int(round(float(v)))}")
            else:
                cells.append(format(float(v), fmt))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


STD_COLS = [
    ("method", "Method", "s"),
    ("n_groups", "Groups", "d"),
    ("r2_all", "R² ↑", ".4f"),
    ("r2_de50", "R²_de50 ↑", ".4f"),
    ("r2_de100", "R²_de100 ↑", ".4f"),
    ("pcc_de50", "PCC_de50 ↑", ".4f"),
    ("mse_de50", "MSE_de ↓", ".4f"),
    ("pr_delta_de50", "PrΔ_de50 ↑", ".4f"),
    ("sp_delta_de50", "Sp_de50 ↑", ".4f"),
    ("sign_acc_de50", "SignAcc ↑", ".3f"),
    ("energy_de50", "Energy ↓", ".4f"),
    ("sc_var", "SC Var", ".2f"),
    ("cov_frob_err_de", "CovFrob ↓", ".3f"),
    ("gene_corr_mae_de", "CorrMAE ↓", ".4f"),
]


def analyze_dataset(root: Path, dataset: str, out_dir: Path, seed: Optional[int] = None) -> str:
    recs = load_native_results(root, dataset, seed=seed)
    if not recs:
        return ""
    ct_meta, dr_meta = load_obs_meta(dataset)

    md_parts = [f"# Plan A Tahoe Analysis: `{dataset}`\n"]
    # Group by split
    by_split: Dict[str, List[Tuple[Dict, pd.DataFrame]]] = {}
    for item, pg in recs:
        by_split.setdefault(item["split"], []).append((item, pg))

    all_rows = []
    for sp, items in sorted(by_split.items()):
        sp_rows = []
        for item, pg in items:
            row = flatten_ood_row(item)
            row["family"] = item.get("family", "")
            sp_rows.append(row)
            all_rows.append(row)
        df_sp = sort_by_method(pd.DataFrame(sp_rows))
        md_parts.append(f"## Split `{sp}` (Overall OOD)\n")
        cols_full = STD_COLS + [("up25_pr_delta", "Up25 PrΔ ↑", ".4f"), ("bal50_pr_delta", "Bal50 PrΔ ↑", ".4f"), ("train_sec", "Train(s)", ".0f")]
        md_parts.append(fmt_md_table(df_sp, cols_full) + "\n")

        # Dataset-specific stratifications
        if dataset == "tahoe_clean3" and not ct_meta.empty:
            for plate in sorted(ct_meta["plate"].unique()):
                p_rows = []
                for item, pg in items:
                    m = pg.merge(ct_meta[["plate"]], left_on="cell_type", right_index=True, how="left")
                    sub = m[m["plate"] == plate]
                    if not sub.empty:
                        d = agg_pg(sub)
                        d["method"] = item["method"]
                        d["family"] = item["family"]
                        p_rows.append(d)
                if p_rows:
                    md_parts.append(f"### `{sp}` — Plate `{plate}` Breakdown\n")
                    md_parts.append(fmt_md_table(sort_by_method(pd.DataFrame(p_rows)), STD_COLS) + "\n")

        elif dataset == "tahoe_rep" and not ct_meta.empty:
            ood_orgs = FIVE_ORGAN_FOLDS.get(sp, set())
            for reg_name, cond_fn in [
                ("Within-Plate Unseen Organ (P6 OOD)", lambda m: (m["plate"] == "plate6") & (m["organ"].isin(ood_orgs))),
                ("Cross-Plate Replicate (P6 -> P14 Seen Organs)", lambda m: (m["plate"] == "plate14") & (~m["organ"].isin(ood_orgs))),
                ("Cross-Plate + Unseen Organ (P6 -> P14 OOD Organs)", lambda m: (m["plate"] == "plate14") & (m["organ"].isin(ood_orgs))),
            ]:
                r_rows = []
                for item, pg in items:
                    m = pg.merge(ct_meta[["plate", "organ"]], left_on="cell_type", right_index=True, how="left")
                    sub = m[cond_fn(m)]
                    if not sub.empty:
                        d = agg_pg(sub)
                        d["method"] = item["method"]
                        d["family"] = item["family"]
                        r_rows.append(d)
                if r_rows:
                    md_parts.append(f"### `{sp}` — {reg_name}\n")
                    md_parts.append(fmt_md_table(sort_by_method(pd.DataFrame(r_rows)), STD_COLS) + "\n")

        elif dataset == "tahoe_crossplate" and not ct_meta.empty and not dr_meta.empty:
            ood_orgs = FIVE_ORGAN_FOLDS.get(sp, set())
            if sp == "split_newdrug":
                strata = [
                    ("Plate 6 — All 92 Unseen Drugs", lambda m: m["plate"] == "plate6"),
                    ("Plate 14 — All 92 Unseen Drugs (Independent Replicate)", lambda m: m["plate"] == "plate14"),
                    ("Plate 6 + 14 — Shared Scaffold (29 Unseen Drugs)", lambda m: m["scaffold_family"] == "shared"),
                    ("Plate 6 + 14 — Novel Scaffold (60 Unseen Drugs)", lambda m: m["scaffold_family"] == "new"),
                ]
            else:
                strata = [
                    ("TRUE DUAL ZERO-SHOT: Unseen Organ + Unseen Drug (P6 + P14)", lambda m: m["plate"].isin(["plate6", "plate14"]) & m["organ"].isin(ood_orgs)),
                    ("TRUE DUAL ZERO-SHOT — Shared Scaffold (P6 + P14)", lambda m: m["plate"].isin(["plate6", "plate14"]) & m["organ"].isin(ood_orgs) & (m["scaffold_family"] == "shared")),
                    ("TRUE DUAL ZERO-SHOT — Novel Scaffold (P6 + P14)", lambda m: m["plate"].isin(["plate6", "plate14"]) & m["organ"].isin(ood_orgs) & (m["scaffold_family"] == "new")),
                    ("Seen Organ + Unseen Drug (P6 + P14)", lambda m: m["plate"].isin(["plate6", "plate14"]) & (~m["organ"].isin(ood_orgs))),
                    ("Unseen Organ + Seen Drug (P3 + P9 + P12)", lambda m: m["plate"].isin(["plate3", "plate9", "plate12"]) & m["organ"].isin(ood_orgs)),
                ]
            for reg_name, cond_fn in strata:
                r_rows = []
                for item, pg in items:
                    m = pg.merge(ct_meta[["plate", "organ"]], left_on="cell_type", right_index=True, how="left")
                    m = m.merge(dr_meta[["scaffold_family", "moa_fine"]], left_on="drug", right_index=True, how="left")
                    sub = m[cond_fn(m)]
                    if not sub.empty:
                        d = agg_pg(sub)
                        d["method"] = item["method"]
                        d["family"] = item["family"]
                        r_rows.append(d)
                if r_rows:
                    md_parts.append(f"### `{sp}` — {reg_name}\n")
                    md_parts.append(fmt_md_table(sort_by_method(pd.DataFrame(r_rows)), STD_COLS) + "\n")

    if len(by_split) > 1 and all_rows:
        df_all = pd.DataFrame(all_rows)
        num_cols = [c for c, _, fmt in STD_COLS if fmt != "s" and c in df_all.columns]
        if "up25_pr_delta" in df_all.columns:
            num_cols += ["up25_pr_delta", "bal50_pr_delta"]
        macro = df_all.groupby(["family", "method"], as_index=False)[num_cols].mean()
        counts = df_all.groupby("family")["split"].nunique().rename("n_splits")
        macro = macro.merge(counts, on="family")
        macro = sort_by_method(macro)
        md_parts.insert(1, f"## Macro Average Across {len(by_split)} Splits\n" + fmt_md_table(macro, [("method", "Method", "s"), ("n_splits", "Splits", "d")] + STD_COLS[2:]) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    md_text = "\n".join(md_parts)
    (out_dir / f"{dataset}_plan_a_report.md").write_text(md_text, encoding="utf-8")
    if all_rows:
        pd.DataFrame(all_rows).to_csv(out_dir / f"{dataset}_plan_a_summary.csv", index=False)
    print(f"Wrote {out_dir / f'{dataset}_plan_a_report.md'}")
    return md_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=RESULTS)
    ap.add_argument("--datasets", nargs="+", default=["tahoe_clean3", "tahoe_rep", "tahoe_crossplate"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "plan_a_reports")
    args = ap.parse_args()
    for ds in args.datasets:
        txt = analyze_dataset(args.root, ds, args.out_dir, seed=args.seed)
        if txt:
            print("\n" + txt[:3500])


if __name__ == "__main__":
    main()
