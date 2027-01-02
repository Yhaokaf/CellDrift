#!/usr/bin/env python3
"""Phase 5: Comprehensive Statistical Aggregation & Multi-Seed / Multi-Fold / Organ / Line / Drug Suite.

Implements Section 13 requirements:
  - Paired comparisons on the identical base checkpoint
  - Mean +/- Std across folds and across seeds (keeping per-fold and per-seed tables explicit so
    repeated seeds/plates are NEVER mistakenly treated as independent biological replicates)
  - Per-organ, per-cell-line, and drug-level paired improvement tables
  - Cluster-bootstrap 95% CIs (by cell line and by drug)
  - 4-type permutation test aggregation (Global, Within-Seen, Within-Unseen, Within-Drug)
  - Reliability calibration curve bin tables (Predicted alpha vs Observed pooled Oracle alpha)
  - Explicit separation of Deployable OOC-Calibrated Methods vs Diagnostic Oracles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.reliability import eval_alpha_mse, solve_pooled_oracle_alpha  # noqa: E402

RES_DIR = ROOT / "results" / "section7_reliability"
EVAL_DIR = ROOT / "outputs" / "section7_reliability" / "predictions"


def build_calibration_curve(
    df_pg: pd.DataFrame,
    df_feat: pd.DataFrame,
    method_col: str,
    ref_tag: str = "refB",
    panel: str = "de50",
    n_bins: int = 8,
) -> pd.DataFrame:
    """Compute binned reliability calibration curve: Predicted alpha vs Observed pooled Oracle alpha."""
    a_pred = df_pg[f"alpha_{method_col}"].to_numpy(dtype=np.float64)
    e_rr = df_feat[f"{ref_tag}_{panel}_e_rr"].to_numpy(dtype=np.float64)
    e_hh = df_feat[f"{ref_tag}_{panel}_e_hh"].to_numpy(dtype=np.float64)
    e_hr = df_feat[f"{ref_tag}_{panel}_e_hr"].to_numpy(dtype=np.float64)
    valid = np.isfinite(a_pred)
    if valid.sum() < n_bins * 5 or np.std(a_pred[valid]) < 1e-8:
        return pd.DataFrame()
    a_v = a_pred[valid]
    qs = np.unique(np.quantile(a_v, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) < 3:
        return pd.DataFrame()
    bins = np.digitize(a_v, qs[1:-1], right=True)
    rows = []
    for b in range(len(qs) - 1):
        m = bins == b
        if m.sum() < 5:
            continue
        idx = np.flatnonzero(valid)[m]
        obs_pooled = float(solve_pooled_oracle_alpha(e_hr[idx], e_hh[idx])[0])
        obs_mean = float(np.mean(df_pg["alpha_oracle_cd"].to_numpy()[idx]))
        pred_mean = float(np.mean(a_pred[idx]))
        mse_pred = float(np.mean(eval_alpha_mse(e_rr[idx], e_hh[idx], e_hr[idx], a_pred[idx])))
        mse_orc = float(np.mean(eval_alpha_mse(e_rr[idx], e_hh[idx], e_hr[idx], obs_pooled)))
        rows.append({
            "method": method_col,
            "bin": int(b),
            "n_groups": int(len(idx)),
            "pred_alpha_mean": pred_mean,
            "obs_pooled_oracle_alpha": obs_pooled,
            "obs_cd_oracle_alpha_mean": obs_mean,
            "abs_cal_error": abs(pred_mean - obs_pooled),
            "bin_mse_pred": mse_pred,
            "bin_mse_bin_oracle": mse_orc,
        })
    return pd.DataFrame(rows)


def aggregate_experiment_suite(eval_dir: Path, out_tables: Path) -> None:
    out_tables.mkdir(parents=True, exist_ok=True)
    sum_files = sorted(eval_dir.glob("*_summary.csv"))
    if not sum_files:
        print(f"No *_summary.csv files found in {eval_dir}", flush=True)
        return

    df_all = pd.concat([pd.read_csv(f) for f in sum_files], ignore_index=True)
    df_all.to_csv(out_tables / "all_runs_summary_raw.csv", index=False)

    # 1. Aggregate across seeds & folds (keeping dataset, split-group if locked, version, ref_tag, panel, loss_type, regime_filter, subset, method)
    # Keep tahoe_rep:split (locked confirmatory) and tahoe_crossplate splits separate from tahoe_rep:split2 so they never accidentally pool!
    df_all["cohort_key"] = df_all["dataset"].astype(str)
    mask_rep_locked = (df_all["dataset"] == "tahoe_rep") & (df_all["split"] == "split")
    df_all.loc[mask_rep_locked, "cohort_key"] = "tahoe_rep_locked_split"
    mask_cp = df_all["dataset"] == "tahoe_crossplate"
    df_all.loc[mask_cp, "cohort_key"] = "tahoe_crossplate_" + df_all.loc[mask_cp, "split"].astype(str)

    group_cols = ["cohort_key", "dataset", "version", "ref_tag", "panel", "loss_type", "regime_filter", "subset", "method", "category", "is_oracle"]
    # First average across folds per seed (so each seed is 1 replicate), THEN mean ± std across seeds!
    per_seed = (
        df_all.groupby(group_cols + ["seed"], dropna=False, as_index=False)
        .agg(
            n_splits=("split", "nunique"),
            n_groups_total=("n_groups", "sum"),
            mse_target=("mse_target", "mean"),
            mse_all=("mse_all", "mean"),
            r2_de50_raw=("r2_de50_raw", "mean"),
            r2_de50_clipped=("r2_de50_clipped", "mean"),
            pr_delta_de50=("pr_delta_de50", "mean"),
            sp_delta_de50=("sp_delta_de50", "mean"),
            sign_acc_de50=("sign_acc_de50", "mean"),
            alpha_mean=("alpha_mean", "mean"),
            alpha_std=("alpha_std", "mean"),
            rel_mag_effective=("rel_mag_effective", "mean"),
            excess_mse_vs_ref=("excess_mse_vs_ref", "mean"),
            neg_transfer_rate=("neg_transfer_rate", "mean"),
            pos_align_overcorr_rate=("pos_align_overcorr_rate", "mean"),
            oracle_regret_cd=("oracle_regret_cd", "mean"),
            oracle_regret_ctx=("oracle_regret_ctx", "mean"),
            adaptive_gain_vs_const=("adaptive_gain_vs_const", "mean"),
            adaptive_gain_ci_ct_lo=("adaptive_gain_ci_ct_lo", "mean"),
            adaptive_gain_ci_ct_hi=("adaptive_gain_ci_ct_hi", "mean"),
            adaptive_gain_ci_drug_lo=("adaptive_gain_ci_drug_lo", "mean"),
            adaptive_gain_ci_drug_hi=("adaptive_gain_ci_drug_hi", "mean"),
            drug_win_rate_vs_const=("drug_win_rate_vs_const", "mean"),
            oracle_gap_closed_cd=("oracle_gap_closed_cd", "mean"),
            oracle_gap_closed_ctx=("oracle_gap_closed_ctx", "mean"),
            spearman_alpha_vs_oracle=("spearman_alpha_vs_oracle", "mean"),
        )
    )
    per_seed.to_csv(out_tables / "summary_per_seed.csv", index=False)

    # Per-split average across seeds (for per-fold reporting)
    per_split = (
        df_all.groupby(group_cols + ["split"], dropna=False, as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_groups=("n_groups", "first"),
            mse_target_mean=("mse_target", "mean"),
            mse_target_std=("mse_target", "std"),
            mse_all_mean=("mse_all", "mean"),
            alpha_mean=("alpha_mean", "mean"),
            neg_transfer_rate=("neg_transfer_rate", "mean"),
            adaptive_gain_mean=("adaptive_gain_vs_const", "mean"),
            adaptive_gain_std=("adaptive_gain_vs_const", "std"),
            oracle_regret_cd=("oracle_regret_cd", "mean"),
        )
    )
    per_split.to_csv(out_tables / "summary_per_split.csv", index=False)

    # Grand summary across seeds (mean ± std across seeds)
    grand = (
        per_seed.groupby(group_cols, dropna=False, as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_splits=("n_splits", "max"),
            n_groups_total=("n_groups_total", "max"),
            mse_target_mean=("mse_target", "mean"),
            mse_target_std=("mse_target", "std"),
            mse_all_mean=("mse_all", "mean"),
            r2_de50_raw_mean=("r2_de50_raw", "mean"),
            pr_delta_de50_mean=("pr_delta_de50", "mean"),
            sign_acc_de50_mean=("sign_acc_de50", "mean"),
            alpha_mean=("alpha_mean", "mean"),
            neg_transfer_rate_mean=("neg_transfer_rate", "mean"),
            pos_align_overcorr_rate_mean=("pos_align_overcorr_rate", "mean"),
            oracle_regret_cd_mean=("oracle_regret_cd", "mean"),
            oracle_regret_ctx_mean=("oracle_regret_ctx", "mean"),
            adaptive_gain_mean=("adaptive_gain_vs_const", "mean"),
            adaptive_gain_std=("adaptive_gain_vs_const", "std"),
            adaptive_gain_ci_ct_lo=("adaptive_gain_ci_ct_lo", "mean"),
            adaptive_gain_ci_ct_hi=("adaptive_gain_ci_ct_hi", "mean"),
            adaptive_gain_ci_drug_lo=("adaptive_gain_ci_drug_lo", "mean"),
            adaptive_gain_ci_drug_hi=("adaptive_gain_ci_drug_hi", "mean"),
            drug_win_rate_mean=("drug_win_rate_vs_const", "mean"),
            oracle_gap_closed_cd_mean=("oracle_gap_closed_cd", "mean"),
            oracle_gap_closed_ctx_mean=("oracle_gap_closed_ctx", "mean"),
            spearman_alpha_vs_oracle_mean=("spearman_alpha_vs_oracle", "mean"),
        )
    )
    grand.to_csv(out_tables / "summary_grand_mean_std.csv", index=False)

    # 2. Aggregate permutation tests
    perm_files = [f for f in sorted(eval_dir.glob("*_permutations.csv")) if f.stat().st_size > 5]
    if perm_files:
        df_perm = pd.concat([pd.read_csv(f) for f in perm_files], ignore_index=True)
        df_perm.to_csv(out_tables / "all_permutations_raw.csv", index=False)

    # 3. Per-organ, per-cell-line, and per-drug paired summaries from per_group parquets (for main output_space refB de50)
    pg_files = sorted(eval_dir.glob("*_output_space_refB_de50_*_per_group.parquet"))
    if pg_files:
        organ_rows, line_rows, drug_rows = [], [], []
        for pf in pg_files:
            df_pg = pd.read_parquet(pf)
            ds = str(df_pg["dataset"].iloc[0])
            sp = str(df_pg["split"].iloc[0])
            sd = int(df_pg["seed"].iloc[0])
            cand_cols = [c[4:] for c in df_pg.columns if c.startswith("mse_") and c not in ("mse_ref", "mse_oracle_cd")]

            for gcol, target_list in (("organ", organ_rows), ("cell_type", line_rows), ("drug", drug_rows)):
                for gval, sub in df_pg.groupby(gcol, observed=True):
                    rec = {
                        "dataset": ds,
                        "split": sp,
                        "seed": sd,
                        "tag": pf.stem,
                        gcol: str(gval),
                        "is_unseen_organ_frac": float(sub["is_unseen_organ"].mean()),
                        "n_groups": int(len(sub)),
                        "mse_ref": float(sub["mse_ref"].mean()),
                        "mse_oracle_cd": float(sub["mse_oracle_cd"].mean()),
                        "alpha_oracle_cd": float(sub["alpha_oracle_cd"].mean()),
                    }
                    for m in cand_cols:
                        rec[f"mse_{m}"] = float(sub[f"mse_{m}"].mean())
                        if f"alpha_{m}" in sub.columns:
                            rec[f"alpha_{m}"] = float(sub[f"alpha_{m}"].mean())
                    if "mse_val_tuned_best_const" in rec and "mse_A4_drug_aware" in rec:
                        rec["gain_A4_vs_const"] = rec["mse_val_tuned_best_const"] - rec["mse_A4_drug_aware"]
                    if "mse_val_tuned_best_const" in rec and "mse_A3_dual_distance" in rec:
                        rec["gain_A3_vs_const"] = rec["mse_val_tuned_best_const"] - rec["mse_A3_dual_distance"]
                    if "mse_orig_scgpt_gate_tau25" in rec and "mse_A4_drug_aware" in rec:
                        rec["gain_A4_vs_orig"] = rec["mse_orig_scgpt_gate_tau25"] - rec["mse_A4_drug_aware"]
                    target_list.append(rec)

        if organ_rows:
            pd.DataFrame(organ_rows).to_csv(out_tables / "breakdown_per_organ.csv", index=False)
        if line_rows:
            pd.DataFrame(line_rows).to_csv(out_tables / "breakdown_per_cell_line.csv", index=False)
        if drug_rows:
            pd.DataFrame(drug_rows).to_csv(out_tables / "breakdown_per_drug.csv", index=False)

    # 4. Calibration curves (Predicted alpha vs Observed pooled Oracle alpha) on tahoe_clean3 5-fold & tahoe_rep P14
    cache_root = ROOT / "outputs" / "section7_reliability" / "caches"
    cal_curves = []
    # 4a. tahoe_clean3 5-fold pooled (s1327, unseen_ctx_only)
    c3_pgs, c3_fts = [], []
    for sp in ("split", "split2", "split3", "split4", "split5"):
        pf = eval_dir / f"tahoe_clean3_{sp}_s1327_output_space_refB_de50_unseen_ctx_only_per_group.parquet"
        ff = cache_root / f"tahoe_clean3_{sp}_s1327" / "features.parquet"
        if pf.exists() and ff.exists():
            c3_pgs.append(pd.read_parquet(pf))
            c3_fts.append(pd.read_parquet(ff))
    if c3_pgs:
        pg_c3 = pd.concat(c3_pgs, ignore_index=True)
        ft_c3 = pd.concat(c3_fts, ignore_index=True)
        for m in ("orig_scgpt_gate_tau25", "A2_scgpt_cell", "A3_dual_distance", "A4_drug_ooc", "A4_drug_aware", "A5_factorized"):
            if f"alpha_{m}" in pg_c3.columns:
                cc = build_calibration_curve(pg_c3, ft_c3, m, ref_tag="refB", panel="de50", n_bins=8)
                if len(cc):
                    cc.insert(0, "cohort", "tahoe_clean3_5fold_s1327")
                    cal_curves.append(cc)
    # 4b. tahoe_rep P14 (s1327, unseen_ctx_only)
    p14_pf = eval_dir / "tahoe_rep_split2_s1327_output_space_refB_de50_unseen_ctx_only_per_group.parquet"
    p14_ff = cache_root / "tahoe_rep_split2_s1327" / "features.parquet"
    if p14_pf.exists() and p14_ff.exists():
        pg_p = pd.read_parquet(p14_pf)
        ft_p = pd.read_parquet(p14_ff)
        ft_p = ft_p[ft_p["plate_num"] == 14].reset_index(drop=True)
        for m in ("orig_scgpt_gate_tau25", "A2_scgpt_cell", "A3_dual_distance", "A4_drug_ooc", "A4_drug_aware", "A5_factorized"):
            if f"alpha_{m}" in pg_p.columns:
                cc = build_calibration_curve(pg_p, ft_p, m, ref_tag="refB", panel="de50", n_bins=8)
                if len(cc):
                    cc.insert(0, "cohort", "tahoe_rep_p14_s1327")
                    cal_curves.append(cc)
    if cal_curves:
        pd.concat(cal_curves, ignore_index=True).to_csv(out_tables / "calibration_curves.csv", index=False)

    print(f"[aggregated statistics] wrote tables to {out_tables}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(EVAL_DIR))
    ap.add_argument("--out-tables", default=str(RES_DIR / "tables"))
    args = ap.parse_args()
    aggregate_experiment_suite(Path(args.eval_dir), Path(args.out_tables))


if __name__ == "__main__":
    main()
