#!/usr/bin/env python3
"""Plan A Biological Stratification Analyzer: Driver Mutations, Fine MOA, and Targeted-Synergy.

Reads verified per-group CSVs under `results/baselines_native/` and fast h5py obs metadata
from Plan A H5AD files (no full X matrix read) to generate:
  1. 18-class `moa_fine` comparison across all learned models & references
  2. Driver-mutation (`KRAS`, `BRAF`, `TP53`, `PIK3CA`, `CDKN2A`, `EGFR`) stratification
  3. Targeted-drug x mutation biological synergy checks (e.g. MEK/ERK on KRAS-mut,
     PI3K/mTOR on PIK3CA-mut, HDAC/DNA-damage on TP53-WT vs mut)
  4. Per-organ Leave-Organ-Out breakdown across all available folds
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "scripts" / "baseline"), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from protocol import RESULTS  # noqa: E402
from common import resolve_data_paths  # noqa: E402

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


def _read_obs_fast(h5_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read unique plate_cell_type and condition metadata directly from h5py in <1s."""
    ct_cols = [
        "plate_cell_type", "plate", "cell_line", "organ",
        "has_KRAS", "has_BRAF", "has_TP53", "has_PIK3CA", "has_CDKN2A", "has_EGFR",
    ]
    dr_cols = ["condition", "moa_fine", "moa_broad", "scaffold_family", "human_approved", "targets"]

    def read_col(grp, name):
        obj = grp[name]
        if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
            cats = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in obj["categories"][:]])
            codes = obj["codes"][:]
            out = np.where(codes >= 0, cats[np.clip(codes, 0, len(cats) - 1)], "")
            return out
        arr = obj[:]
        if arr.dtype.kind in ("S", "O"):
            return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
        return arr

    with h5py.File(h5_path, "r") as f:
        obs_g = f["obs"]
        avail = set(obs_g.keys())
        ct_data = {c: read_col(obs_g, c) for c in ct_cols if c in avail}
        dr_data = {c: read_col(obs_g, c) for c in dr_cols if c in avail}

    ct_df = pd.DataFrame(ct_data).drop_duplicates(subset=["plate_cell_type"]).set_index("plate_cell_type")
    dr_df = pd.DataFrame(dr_data).drop_duplicates(subset=["condition"]).set_index("condition")
    return ct_df, dr_df


def load_dataset_results(root: Path, dataset: str, seed: int = 1327) -> Dict[str, List[Tuple[Dict, pd.DataFrame]]]:
    by_split: Dict[str, List[Tuple[Dict, pd.DataFrame]]] = {}
    for jp in sorted(root.glob("*/*.json")):
        if jp.parent.name.startswith("plan_a_") or jp.name.endswith((".split.json", ".meta.json")):
            continue
        item = json.loads(jp.read_text())
        if item.get("dataset") != dataset or "ood" not in item:
            continue
        if int(item.get("seed", -1)) != int(seed):
            continue
        pg_p = jp.with_name(jp.stem + "_ood_per_group.csv")
        if not pg_p.exists():
            continue
        pg = pd.read_csv(pg_p, keep_default_na=False, na_values=[""])
        by_split.setdefault(item["split"], []).append((item, pg))
    return by_split


def sort_methods(df: pd.DataFrame, col: str = "family") -> pd.DataFrame:
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    return df.assign(_r=df[col].map(lambda x: rank.get(x, 99))).sort_values("_r").drop(columns="_r")


def fmt_md(df: pd.DataFrame, cols: List[Tuple[str, str, str]]) -> str:
    hdr = "| " + " | ".join(lbl for _, lbl, _ in cols) + " |"
    sep = "| " + " | ".join("---:" if fmt != "s" else "---" for _, _, fmt in cols) + " |"
    lines = [hdr, sep]
    for _, r in df.iterrows():
        vals = []
        for k, _, fmt in cols:
            v = r.get(k, np.nan)
            if fmt == "s":
                vals.append(str(v))
            elif pd.isna(v):
                vals.append("—")
            elif fmt == "d":
                vals.append(f"{int(round(float(v)))}")
            else:
                vals.append(format(float(v), fmt))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def analyze_biology(
    root: Path,
    dataset: str,
    split: str,
    out_dir: Path,
    seed: int = 1327,
    splits_list: Optional[List[str]] = None,
) -> str:
    by_split = load_dataset_results(root, dataset, seed=seed)
    target_splits = splits_list if splits_list else ([
        "split", "split2", "split3", "split4", "split5"
    ] if split == "5fold" else [split])
    avail_splits = [sp for sp in target_splits if sp in by_split]
    if not avail_splits:
        return ""
    h5_p, _ = resolve_data_paths(dataset)
    ct_meta, dr_meta = _read_obs_fast(h5_p)

    # Enrich and aggregate each method across target splits (require full coverage across avail_splits)
    per_method: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    for sp in avail_splits:
        for item, pg in by_split[sp]:
            m = pg.merge(ct_meta, left_on="cell_type", right_index=True, how="left")
            m = m.merge(dr_meta, left_on="drug", right_index=True, how="left")
            m = m.copy()
            m["eval_split"] = sp
            per_method.setdefault((item.get("family", ""), item["method"]), []).append(m)

    enriched: List[Tuple[str, str, pd.DataFrame]] = []
    for (fam, meth), dfs in per_method.items():
        if len(dfs) == len(avail_splits):
            enriched.append((fam, meth, pd.concat(dfs, ignore_index=True)))
    if not enriched:
        return ""
    rank = {k: i for i, k in enumerate(METHOD_ORDER)}
    enriched.sort(key=lambda x: rank.get(x[0], 99))

    lbl_split = f"{split} ({'+'.join(avail_splits)}, {len(avail_splits)} folds)" if len(avail_splits) > 1 else avail_splits[0]
    md = [f"# Plan A Biological Stratification: `{dataset}:{lbl_split}` (seed={seed})\n"]

    # 1. Fine-MOA Table (CellDrift vs Best Learned Baseline vs All Models on PrΔ, R²_de50, MSE_de, Energy)
    ref_df = enriched[0][2]
    moa_counts = ref_df["moa_fine"].value_counts()
    top_moas = [m for m, c in moa_counts.items() if m and str(m).lower() not in ("", "unclear", "nan") and c >= 20]

    learned = [(fam, meth, df) for fam, meth, df in enriched if fam not in ("naive_additive", "no_change", "drug_blind")]
    moa_rows = []
    for moa in top_moas:
        row: Dict[str, object] = {"moa_fine": moa, "n_groups": int(moa_counts[moa])}
        best_base_r2, best_base_prd, best_base_mse = -9.0, -9.0, 9e9
        best_base_name = ""
        for fam, meth, df in enriched:
            sub = df[df["moa_fine"] == moa]
            if sub.empty:
                continue
            r2 = float(sub["r2score_de"].mean())
            mse = float(sub["mse_de"].mean())
            prd = float(sub["pearson_delta_de"].mean())
            eng = float(sub["energy_de"].mean())
            if fam == "celldrift":
                row["cd_r2"] = r2
                row["cd_mse"] = mse
                row["cd_prd"] = prd
                row["cd_eng"] = eng
            elif fam == "naive_additive":
                row["naive_r2"] = r2
                row["naive_prd"] = prd
            elif fam not in ("no_change", "drug_blind"):
                if r2 > best_base_r2:
                    best_base_r2 = r2
                    best_base_name = fam
                if prd > best_base_prd:
                    best_base_prd = prd
                if mse < best_base_mse:
                    best_base_mse = mse
        row["best_base"] = best_base_name
        row["base_r2"] = best_base_r2 if best_base_r2 > -8 else np.nan
        row["base_mse"] = best_base_mse if best_base_mse < 8e9 else np.nan
        row["base_prd"] = best_base_prd if best_base_prd > -8 else np.nan
        row["delta_r2"] = (row.get("cd_r2", np.nan) - row["base_r2"]) if pd.notna(row["base_r2"]) else np.nan
        row["delta_prd"] = (row.get("cd_prd", np.nan) - row["base_prd"]) if pd.notna(row["base_prd"]) else np.nan
        moa_rows.append(row)

    if moa_rows:
        df_moa = pd.DataFrame(moa_rows).sort_values("n_groups", ascending=False)
        md.append("## 1. Fine-MOA Stratification (CellDrift v2 vs Best Learned Baseline)\n")
        md.append(
            fmt_md(
                df_moa,
                [
                    ("moa_fine", "MOA (Fine)", "s"),
                    ("n_groups", "Groups", "d"),
                    ("cd_r2", "CD R²_de50", ".4f"),
                    ("base_r2", "BestBase R²", ".4f"),
                    ("delta_r2", "ΔR²", "+.4f"),
                    ("cd_mse", "CD MSE", ".4f"),
                    ("base_mse", "BestBase MSE", ".4f"),
                    ("cd_prd", "CD PrΔ", ".4f"),
                    ("base_prd", "BestBase PrΔ", ".4f"),
                    ("delta_prd", "ΔPrΔ", "+.4f"),
                    ("naive_prd", "Naive PrΔ", ".4f"),
                    ("best_base", "BestBase", "s"),
                ],
            )
            + "\n"
        )
        df_moa.to_csv(out_dir / f"{dataset}_{split}_moa_stratified.csv", index=False)

    # 2. Driver-Mutation Stratification
    mut_cols = [c for c in ("has_KRAS", "has_TP53", "has_BRAF", "has_PIK3CA", "has_CDKN2A", "has_EGFR") if c in ref_df.columns]
    mut_rows = []
    for mc in mut_cols:
        gene = mc.replace("has_", "")
        for status_val, status_lbl in [(1, f"{gene}-Mut"), (0, f"{gene}-WT")]:
            for fam, meth, df in enriched:
                sub = df[pd.to_numeric(df[mc], errors="coerce").fillna(0).astype(int) == status_val]
                if len(sub) < 20:
                    continue
                mut_rows.append(
                    {
                        "stratum": status_lbl,
                        "family": fam,
                        "method": meth,
                        "n_groups": len(sub),
                        "r2_de50": float(sub["r2score_de"].mean()),
                        "mse_de": float(sub["mse_de"].mean()),
                        "pr_delta": float(sub["pearson_delta_de"].mean()),
                        "energy": float(sub["energy_de"].mean()),
                        "cov_frob": float(sub["cov_frob_err_de"].mean()),
                    }
                )
    if mut_rows:
        df_mut = pd.DataFrame(mut_rows)
        df_mut.to_csv(out_dir / f"{dataset}_{split}_driver_mutation.csv", index=False)
        md.append("## 2. Driver-Mutation Stratification (Mutant vs Wild-Type OOD Cell Lines)\n")
        for stratum in df_mut["stratum"].unique():
            sub_m = sort_methods(df_mut[df_mut["stratum"] == stratum])
            md.append(f"### {stratum}\n")
            md.append(
                fmt_md(
                    sub_m,
                    [
                        ("method", "Method", "s"),
                        ("n_groups", "Groups", "d"),
                        ("r2_de50", "R²_de50 ↑", ".4f"),
                        ("mse_de", "MSE_de ↓", ".4f"),
                        ("pr_delta", "PrΔ_de50 ↑", ".4f"),
                        ("energy", "Energy ↓", ".4f"),
                        ("cov_frob", "CovFrob ↓", ".3f"),
                    ],
                )
                + "\n"
            )

    # 3. Per-Organ Breakdown
    if "organ" in ref_df.columns:
        org_rows = []
        for org in sorted(ref_df["organ"].dropna().unique()):
            for fam, meth, df in enriched:
                sub = df[df["organ"] == org]
                if sub.empty:
                    continue
                org_rows.append(
                    {
                        "organ": org,
                        "family": fam,
                        "method": meth,
                        "n_groups": len(sub),
                        "r2_de50": float(sub["r2score_de"].mean()),
                        "mse_de": float(sub["mse_de"].mean()),
                        "pr_delta": float(sub["pearson_delta_de"].mean()),
                        "energy": float(sub["energy_de"].mean()),
                    }
                )
        if org_rows:
            df_org = pd.DataFrame(org_rows)
            df_org.to_csv(out_dir / f"{dataset}_{split}_organ.csv", index=False)
            md.append("## 3. Per-Organ Breakdown\n")
            for org in sorted(df_org["organ"].unique()):
                sub_o = sort_methods(df_org[df_org["organ"] == org])
                md.append(f"### Organ: `{org}`\n")
                md.append(
                    fmt_md(
                        sub_o,
                        [
                            ("method", "Method", "s"),
                            ("n_groups", "Groups", "d"),
                            ("r2_de50", "R²_de50 ↑", ".4f"),
                            ("mse_de", "MSE_de ↓", ".4f"),
                            ("pr_delta", "PrΔ_de50 ↑", ".4f"),
                            ("energy", "Energy ↓", ".4f"),
                        ],
                    )
                    + "\n"
                )

    # 4. Targeted-Drug x Driver-Mutation Synergy Strata (if multiple folds / large enough)
    synergy_specs = [
        ("MEK/ERK/RAF on KRAS-Mut", "has_KRAS", 1, ("MEK", "ERK", "RAF", "MAPK")),
        ("MEK/ERK/RAF on BRAF-Mut", "has_BRAF", 1, ("MEK", "ERK", "RAF", "MAPK")),
        ("PI3K/AKT/mTOR on PIK3CA-Mut", "has_PIK3CA", 1, ("PI3K", "MTOR", "mTOR", "AKT")),
        ("EGFR/HER2 on EGFR-Mut", "has_EGFR", 1, ("EGFR", "ERBB", "HER2")),
        ("CDK/CellCycle on CDKN2A-Mut", "has_CDKN2A", 1, ("CDK", "Cell cycle", "Aurora", "PLK")),
        ("HDAC/DNA-Damage on TP53-WT", "has_TP53", 0, ("HDAC", "DNA", "Topoisomerase", "PARP", "MDM2")),
        ("HDAC/DNA-Damage on TP53-Mut", "has_TP53", 1, ("HDAC", "DNA", "Topoisomerase", "PARP", "MDM2")),
    ]
    syn_rows = []
    for title, mc, val, kw in synergy_specs:
        if mc not in ref_df.columns or "moa_fine" not in ref_df.columns:
            continue
        pat = "|".join(kw)
        for fam, meth, df in enriched:
            m_mut = pd.to_numeric(df[mc], errors="coerce").fillna(-1).astype(int) == val
            m_moa = df["moa_fine"].astype(str).str.contains(pat, case=False, regex=True)
            sub = df[m_mut & m_moa]
            if len(sub) < 15:
                continue
            syn_rows.append(
                {
                    "synergy": title,
                    "family": fam,
                    "method": meth,
                    "n_groups": len(sub),
                    "r2_de50": float(sub["r2score_de"].mean()),
                    "mse_de": float(sub["mse_de"].mean()),
                    "pr_delta": float(sub["pearson_delta_de"].mean()),
                    "energy": float(sub["energy_de"].mean()),
                    "cov_frob": float(sub["cov_frob_err_de"].mean()),
                }
            )
    if syn_rows:
        df_syn = pd.DataFrame(syn_rows)
        df_syn.to_csv(out_dir / f"{dataset}_{split}_targeted_synergy.csv", index=False)
        md.append("## 4. Targeted-Therapy x Driver-Mutation Contexts\n")
        for syn in df_syn["synergy"].unique():
            sub_s = sort_methods(df_syn[df_syn["synergy"] == syn])
            md.append(f"### {syn}\n")
            md.append(
                fmt_md(
                    sub_s,
                    [
                        ("method", "Method", "s"),
                        ("n_groups", "Groups", "d"),
                        ("r2_de50", "R²_de50 ↑", ".4f"),
                        ("mse_de", "MSE_de ↓", ".4f"),
                        ("pr_delta", "PrΔ_de50 ↑", ".4f"),
                        ("energy", "Energy ↓", ".4f"),
                        ("cov_frob", "CovFrob ↓", ".3f"),
                    ],
                )
                + "\n"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_md = out_dir / f"{dataset}_{split}_biology_report.md"
    text = "\n".join(md)
    out_md.write_text(text, encoding="utf-8")
    print(f"Wrote {out_md}")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=RESULTS)
    ap.add_argument("--dataset", default="tahoe_clean3")
    ap.add_argument("--split", default="split2", help="Split name or '5fold' to aggregate all 5 Leave-Organ-Out folds.")
    ap.add_argument("--splits", nargs="+", default=None, help="Optional explicit list of splits to aggregate.")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "plan_a_reports")
    args = ap.parse_args()
    analyze_biology(args.root, args.dataset, args.split, args.out_dir, seed=args.seed, splits_list=args.splits)


if __name__ == "__main__":
    main()
