#!/usr/bin/env python3
"""Phase 1: Oracle Reliability Decomposition (Section 4) & Reliability Feature Analysis (Section 5).

Operates strictly on extracted caches in `outputs/section7_reliability/caches/` (plus Section 6
baseline caches for cross-architecture Reference A Oracle comparisons and P6 replicate truth).

Produces complete CSV tables & diagnostic markdown summaries under `results/section7_reliability/`:
  1. Multi-granularity Oracle hierarchy (Global, Context, Drug, Drug-Dose, Context x Drug,
     and exploratory PCA Subspace) across Reference A (Exact-Add), Reference B (Strict Shared),
     and Stage1-Shared audit (Section 4.6).
  2. Two-way variance decomposition (Context vs Drug vs Context x Drug Interaction).
  3. Organ-level, within-organ cell-line, drug-level, MOA-grouped, and Cross-Plate (P6 <-> P14)
     reliability consistency tables.
  4. Full Reliability Feature predictive evaluation (all Cellular, Drug, and Prediction features)
     against all 5 reliability targets across all 5 scopes, explicitly separating
     OOD identification (Seen vs Unseen AUROC) from reliability estimation (alpha*, excess_mse).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats as sp_stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.metrics import safe_pearson  # noqa: E402
from celldrift.reliability import (  # noqa: E402
    compute_group_geometry,
    compute_oracle_hierarchy,
    compute_subspace_oracle,
    eval_alpha_mse,
    solve_pooled_oracle_alpha,
    variance_decomposition_two_way,
)

SEC7_CACHE = ROOT / "outputs" / "section7_reliability" / "caches"
SEC6_CACHE = ROOT / "outputs" / "section6_extrapolation" / "cache"
RES_DIR = ROOT / "results" / "section7_reliability"

CELLULAR_SCGPT_FEATS = [
    "d_scgpt_cell_mean",
    "d_scgpt_cell_med",
    "d_scgpt_centroid",
    "d_scgpt_knn3",
    "d_scgpt_knn5",
    "scgpt_local_density",
    "d_scgpt_neg_log_density",
]
CELLULAR_EXPR_FEATS = [
    "d_expr_gene_cos",
    "d_expr_pca50_cos",
    "d_expr_pca50_l2",
    "d_expr_pca128_cos",
    "d_expr_pca128_cos_knn3",
    "d_expr_pca128_l2",
    "d_expr_pca128_std_l2",
    "d_expr_pca50_mahal",
]
CELLULAR_DIST_FEATS = [
    "d_dist_mmd_pca50",
    "d_dist_w2_pca20",
    "d_dist_cov_frob_pca20",
]
DRUG_FEATS = [
    "drug_tanimoto_min_dist",
    "drug_rdkit_min_dist",
    "log_dose",
    "drug_train_resp_mag",
    "drug_train_resp_mag_top500",
    "drug_train_cross_ctx_var",
    "drug_train_ctx_var_ratio",
    "drug_train_resp_consistency",
    "drug_train_dir_consistency",
]
PRED_FEATS_B = [
    "pred_r_hat_norm",
    "pred_r_hat_norm_top500",
    "pred_shared_norm",
    "pred_shared_norm_top500",
    "pred_ungated_norm",
    "pred_rel_mag_proxy",
    "pred_rel_mag_proxy_top500",
    "pred_cos_shared_rhat",
    "pred_cos_shared_rhat_top500",
    "pred_seed_var_all",
    "pred_seed_var_top500",
    "pred_seed_disagreement",
]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return np.nan, np.nan
    r, p = sp_stats.spearmanr(x[m], y[m])
    return float(r), float(p)


def _safe_auroc(y_bin: np.ndarray, score: np.ndarray) -> float:
    m = np.isfinite(score) & np.isfinite(y_bin)
    yb = y_bin[m].astype(int)
    sc = score[m]
    if len(np.unique(yb)) < 2 or np.std(sc) < 1e-12:
        return np.nan
    return float(roc_auc_score(yb, sc))


def _compute_pr_delta_for_alpha(
    q_ref: np.ndarray,
    q_full: np.ndarray,
    mu_ctrl: np.ndarray,
    mu_true: np.ndarray,
    idx_de50: np.ndarray,
    alpha: np.ndarray,
) -> float:
    q_cal = np.maximum(q_ref + alpha[:, None] * (q_full - q_ref), 0.0)
    td = mu_true - mu_ctrl
    pd_ = q_cal - mu_ctrl
    vals = []
    for i in range(len(mu_true)):
        de = idx_de50[i]
        de = de[de >= 0]
        vals.append(safe_pearson(td[i, de], pd_[i, de]))
    return float(np.mean(vals))


def analyze_cohort_oracle(
    cohort_name: str,
    df: pd.DataFrame,
    vec_npz: Optional[Dict[str, np.ndarray]],
    subsets: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Run Section 4 Oracle Reliability Decomposition for one cohort."""
    oracle_rows = []
    vardecomp_rows = []
    subspace_summary = {}

    for ref_tag, ref_label in (
        ("refA", "Exact-Add"),
        ("refB", "PertLift Strict Shared"),
        ("refB1", "PertLift Stage1 Shared (audit)"),
    ):
        for sub_name, mask in subsets.items():
            sub = df.loc[mask].reset_index(drop=True)
            if len(sub) == 0:
                continue
            # DE50 hierarchy
            e_rr = sub[f"{ref_tag}_de50_e_rr"].to_numpy(dtype=np.float64)
            e_hh = sub[f"{ref_tag}_de50_e_hh"].to_numpy(dtype=np.float64)
            e_hr = sub[f"{ref_tag}_de50_e_hr"].to_numpy(dtype=np.float64)
            e_rr_all = sub[f"{ref_tag}_all_e_rr"].to_numpy(dtype=np.float64)
            e_hh_all = sub[f"{ref_tag}_all_e_hh"].to_numpy(dtype=np.float64)
            e_hr_all = sub[f"{ref_tag}_all_e_hr"].to_numpy(dtype=np.float64)

            hier = compute_oracle_hierarchy(
                e_rr, e_hh, e_hr,
                contexts=sub["cell_type"].astype(str).tolist(),
                drugs=sub["drug"].astype(str).tolist(),
                drug_doses=sub["drug_dose"].astype(str).tolist(),
            )
            # Also compute all-gene MSE evaluated at the DE50-optimal alpha (and separate all-gene oracle)
            mse_ung = hier["ungated_one"]["mse_mean"]
            mse_glob = hier["oracle_global"]["mse_mean"]

            # Precompute vectors for PrDelta if available
            has_vec = vec_npz is not None and ref_tag in ("refA", "refB", "refB1")
            if has_vec:
                idx_rows = sub["group_idx"].to_numpy(dtype=int)
                q_ref_key = {"refA": "q_exact_add", "refB": "q_shared_strict", "refB1": "q_shared_stage1"}[ref_tag]
                q_ref_sub = vec_npz[q_ref_key][idx_rows]
                q_full_sub = vec_npz["q_full_ungated"][idx_rows]
                mu_ctrl_sub = vec_npz["mu_ctrl"][idx_rows]
                mu_true_sub = vec_npz["mu_true"][idx_rows]
                idx_de_sub = vec_npz["idx_de50"][idx_rows]

            align_base = float(sub[f"{ref_tag}_de50_alignment"].mean())
            rel_mag_base = float(sub[f"{ref_tag}_de50_rel_mag"].mean())
            pos_overcorr_base = float(sub[f"{ref_tag}_de50_pos_align_overcorr"].mean())

            for level in ("shared_zero", "ungated_one", "oracle_global", "oracle_context", "oracle_drug", "oracle_drug_dose", "oracle_context_drug"):
                info = hier[level]
                a_vec = info["alpha"]
                mse_all_eval = float(np.mean(eval_alpha_mse(e_rr_all, e_hh_all, e_hr_all, a_vec)))
                pr_delta = (
                    _compute_pr_delta_for_alpha(q_ref_sub, q_full_sub, mu_ctrl_sub, mu_true_sub, idx_de_sub, a_vec)
                    if has_vec
                    else np.nan
                )
                # Effective relative magnitude after multiplying r_hat by alpha
                eff_rel_mag = float(np.mean(sub[f"{ref_tag}_de50_rel_mag"].to_numpy() * a_vec))
                oracle_rows.append({
                    "cohort": cohort_name,
                    "subset": sub_name,
                    "ref_tag": ref_tag,
                    "ref_label": ref_label,
                    "oracle_level": level,
                    "n_groups": len(sub),
                    "mse_de50": info["mse_mean"],
                    "mse_all": mse_all_eval,
                    "pr_delta_de50": pr_delta,
                    "alpha_mean": info["alpha_mean"],
                    "alpha_std": info["alpha_std"],
                    "alignment_mean": align_base,
                    "rel_mag_ungated": rel_mag_base,
                    "rel_mag_effective": eff_rel_mag,
                    "neg_transfer_rate": info["neg_transfer_rate"],
                    "pos_align_overcorr_ungated": pos_overcorr_base,
                    "gain_vs_ungated": info["gain_vs_ungated"],
                    "headroom_vs_global": float(mse_glob - info["mse_mean"]),
                    "excess_vs_ref": info["excess_vs_ref"],
                })

            # Two-way variance decomposition of alpha_{c,d} (unweighted and energy-weighted)
            a_cd = hier["oracle_context_drug"]["alpha"]
            for w_name, w_vec in (("unweighted", None), ("energy_weighted", e_hh)):
                vd = variance_decomposition_two_way(
                    a_cd, sub["cell_type"].astype(str).tolist(), sub["drug"].astype(str).tolist(), weights=w_vec
                )
                vd.update({"cohort": cohort_name, "subset": sub_name, "ref_tag": ref_tag, "ref_label": ref_label, "weighting": w_name})
                vardecomp_rows.append(vd)

            # Optional PCA subspace Oracle (diagnostic only, Section 4.5) on full cohort
            if has_vec and sub_name == "all" and ref_tag in ("refA", "refB") and "pca_basis_128" in vec_npz:
                subspace_summary[f"{cohort_name}_{ref_tag}"] = compute_subspace_oracle(
                    r_hat_full=q_full_sub - q_ref_sub,
                    r_true_full=mu_true_sub - q_ref_sub,
                    pca_basis=vec_npz["pca_basis_128"],
                )

    # Organ, Cell-Line, Drug, and MOA breakdowns (for Ref A and Ref B on "all")
    breakdown_rows = []
    for ref_tag, ref_label in (("refA", "Exact-Add"), ("refB", "PertLift Strict Shared")):
        e_rr = df[f"{ref_tag}_de50_e_rr"].to_numpy(dtype=np.float64)
        e_hh = df[f"{ref_tag}_de50_e_hh"].to_numpy(dtype=np.float64)
        e_hr = df[f"{ref_tag}_de50_e_hr"].to_numpy(dtype=np.float64)

        for group_col in ("organ", "cell_type", "drug", "moa_broad", "moa_fine"):
            if group_col not in df.columns:
                continue
            for val, sub in df.groupby(group_col, observed=True):
                if len(sub) < 5:
                    continue
                idx = sub.index.to_numpy()
                a_pool = float(solve_pooled_oracle_alpha(e_hr[idx], e_hh[idx])[0])
                a_cd_sub = sub[f"{ref_tag}_de50_alpha_oracle"].to_numpy(dtype=np.float64)
                m_ung = float(sub[f"{ref_tag}_de50_mse_full"].mean())
                m_ref = float(sub[f"{ref_tag}_de50_mse_ref"].mean())
                m_pool = float(np.mean(eval_alpha_mse(e_rr[idx], e_hh[idx], e_hr[idx], a_pool)))
                breakdown_rows.append({
                    "cohort": cohort_name,
                    "ref_tag": ref_tag,
                    "ref_label": ref_label,
                    "group_by": group_col,
                    "group_value": str(val),
                    "is_unseen_organ_frac": float(sub["is_unseen_organ"].mean()),
                    "n_groups": int(len(sub)),
                    "alpha_pooled": a_pool,
                    "alpha_cd_mean": float(np.mean(a_cd_sub)),
                    "alpha_cd_std": float(np.std(a_cd_sub)),
                    "alignment_mean": float(sub[f"{ref_tag}_de50_alignment"].mean()),
                    "rel_mag_mean": float(sub[f"{ref_tag}_de50_rel_mag"].mean()),
                    "neg_transfer_rate": float(sub[f"{ref_tag}_de50_neg_transfer"].mean()),
                    "mse_ref": m_ref,
                    "mse_ungated": m_ung,
                    "mse_pooled_oracle": m_pool,
                    "gain_pooled": float(m_ung - m_pool),
                })

    return pd.DataFrame(oracle_rows), pd.DataFrame(vardecomp_rows), pd.DataFrame(breakdown_rows), subspace_summary


def analyze_cross_plate_consistency(df_rep_all: pd.DataFrame, vec_rep: Dict[str, np.ndarray]) -> Tuple[pd.DataFrame, Dict]:
    """Cross-plate reliability consistency (Section 4.7 & Figure 2c).

    1. P6 vs P14 on the 9 unseen cell lines (BOTH plates are held out in tahoe_rep:split2 ood!).
    2. P14 vs P6 replicate truth (`p6_replicate_truth.npz`) across all 48 cell lines.
    """
    summary = {}
    pair_rows = []

    # Part 1: Direct P6 vs P14 comparison on the 9 unseen cell lines (model predicts both independently!)
    p6 = df_rep_all[df_rep_all["plate_num"] == 6].copy()
    p14 = df_rep_all[df_rep_all["plate_num"] == 14].copy()
    if len(p6) > 0 and len(p14) > 0:
        for ref_tag in ("refA", "refB"):
            m = p6.merge(
                p14,
                on=["cell_line", "drug"],
                suffixes=("_p6", "_p14"),
            )
            if len(m) < 20:
                continue
            # Cell-line pooled alpha on P6 vs P14
            cl_p6 = m.groupby("cell_line").apply(
                lambda g: float(solve_pooled_oracle_alpha(g[f"{ref_tag}_de50_e_hr_p6"].to_numpy(), g[f"{ref_tag}_de50_e_hh_p6"].to_numpy())[0])
            )
            cl_p14 = m.groupby("cell_line").apply(
                lambda g: float(solve_pooled_oracle_alpha(g[f"{ref_tag}_de50_e_hr_p14"].to_numpy(), g[f"{ref_tag}_de50_e_hh_p14"].to_numpy())[0])
            )
            r_cl, p_cl = _safe_spearman(cl_p6.to_numpy(), cl_p14.to_numpy())

            # Drug pooled alpha on P6 vs P14 (across the 9 unseen lines)
            dr_p6 = m.groupby("drug").apply(
                lambda g: float(solve_pooled_oracle_alpha(g[f"{ref_tag}_de50_e_hr_p6"].to_numpy(), g[f"{ref_tag}_de50_e_hh_p6"].to_numpy())[0])
            )
            dr_p14 = m.groupby("drug").apply(
                lambda g: float(solve_pooled_oracle_alpha(g[f"{ref_tag}_de50_e_hr_p14"].to_numpy(), g[f"{ref_tag}_de50_e_hh_p14"].to_numpy())[0])
            )
            r_dr, p_dr = _safe_spearman(dr_p6.to_numpy(), dr_p14.to_numpy())

            # Group-level alpha_{c,d} P6 vs P14
            a6 = m[f"{ref_tag}_de50_alpha_oracle_p6"].to_numpy()
            a14 = m[f"{ref_tag}_de50_alpha_oracle_p14"].to_numpy()
            r_grp, p_grp = _safe_spearman(a6, a14)

            # Out-of-plate transfer: apply P6-fitted Oracle alpha (context / drug / c*d) directly to P14!
            e_rr14 = m[f"{ref_tag}_de50_e_rr_p14"].to_numpy()
            e_hh14 = m[f"{ref_tag}_de50_e_hh_p14"].to_numpy()
            e_hr14 = m[f"{ref_tag}_de50_e_hr_p14"].to_numpy()
            a_glob6 = float(solve_pooled_oracle_alpha(m[f"{ref_tag}_de50_e_hr_p6"].to_numpy(), m[f"{ref_tag}_de50_e_hh_p6"].to_numpy())[0])
            mse14_ung = float(np.mean(eval_alpha_mse(e_rr14, e_hh14, e_hr14, 1.0)))
            mse14_glob6 = float(np.mean(eval_alpha_mse(e_rr14, e_hh14, e_hr14, a_glob6)))
            mse14_cl6 = float(np.mean(eval_alpha_mse(e_rr14, e_hh14, e_hr14, m["cell_line"].map(cl_p6).to_numpy())))
            mse14_dr6 = float(np.mean(eval_alpha_mse(e_rr14, e_hh14, e_hr14, m["drug"].map(dr_p6).to_numpy())))
            mse14_cd6 = float(np.mean(eval_alpha_mse(e_rr14, e_hh14, e_hr14, a6)))

            summary[f"unseen9_p6_vs_p14_{ref_tag}"] = {
                "n_matched_groups": int(len(m)),
                "n_lines": int(len(cl_p6)),
                "n_drugs": int(len(dr_p6)),
                "spearman_context_alpha": r_cl,
                "p_context_alpha": p_cl,
                "spearman_drug_alpha": r_dr,
                "p_drug_alpha": p_dr,
                "spearman_group_alpha": r_grp,
                "p_group_alpha": p_grp,
                "p14_mse_ungated": mse14_ung,
                "p14_mse_using_p6_global_alpha": mse14_glob6,
                "p14_mse_using_p6_context_alpha": mse14_cl6,
                "p14_mse_using_p6_drug_alpha": mse14_dr6,
                "p14_mse_using_p6_cd_alpha": mse14_cd6,
            }
            for cl in cl_p6.index:
                pair_rows.append({"kind": "unseen9_context", "ref_tag": ref_tag, "key": cl, "alpha_p6": float(cl_p6[cl]), "alpha_p14": float(cl_p14[cl])})
            for dr in dr_p6.index:
                pair_rows.append({"kind": "unseen9_drug", "ref_tag": ref_tag, "key": dr, "alpha_p6": float(dr_p6[dr]), "alpha_p14": float(dr_p14[dr])})

    # Part 2: All 48 P14 lines using independent P6 replicate truth from Section 6 cache
    p6_truth_path = SEC6_CACHE / "tahoe_rep_split2_s1327" / "p6_replicate_truth.npz"
    if p6_truth_path.exists() and vec_rep is not None and len(p14) > 0:
        pz = np.load(p6_truth_path, allow_pickle=True)
        p6_keys = list(pz["keys"])
        p6_delta = pz["delta_p6"]
        p6_map = {str(k): p6_delta[idx] for idx, k in enumerate(p6_keys)}

        for ref_tag, q_key in (("refA", "q_exact_add"), ("refB", "q_shared_strict")):
            idx_rows = p14["group_idx"].to_numpy(dtype=int)
            mu_ctrl = vec_rep["mu_ctrl"][idx_rows]
            q_ref = vec_rep[q_key][idx_rows]
            q_full = vec_rep["q_full_ungated"][idx_rows]
            idx_de = vec_rep["idx_de50"][idx_rows]

            matched_i, e_hh_list, e_hr_p6_list, e_rr_p6_list = [], [], [], []
            for li, (_, row) in enumerate(p14.iterrows()):
                k = f"{row['cell_line']}||{row['drug']}"
                if k not in p6_map:
                    continue
                de = idx_de[li]
                de = de[de >= 0]
                d_p6 = p6_map[k][de]
                d_ref = (q_ref[li, de] - mu_ctrl[li, de])
                d_full = (q_full[li, de] - mu_ctrl[li, de])
                r_hat = d_full - d_ref
                r_p6 = d_p6 - d_ref
                matched_i.append(li)
                e_hh_list.append(float(np.mean(r_hat ** 2)))
                e_hr_p6_list.append(float(np.mean(r_hat * r_p6)))
                e_rr_p6_list.append(float(np.mean(r_p6 ** 2)))

            if len(matched_i) > 100:
                sub = p14.iloc[matched_i].copy()
                sub["e_hh_m"] = e_hh_list
                sub["e_hr_p6"] = e_hr_p6_list
                sub["e_rr_p6"] = e_rr_p6_list
                sub["a_cd_p6truth"] = np.where(sub["e_hh_m"] > 1e-12, np.clip(sub["e_hr_p6"] / np.maximum(sub["e_hh_m"], 1e-12), 0.0, 1.0), 0.0)
                cl_14 = sub.groupby("cell_line").apply(lambda g: float(solve_pooled_oracle_alpha(g[f"{ref_tag}_de50_e_hr"].to_numpy(), g[f"{ref_tag}_de50_e_hh"].to_numpy())[0]))
                cl_6 = sub.groupby("cell_line").apply(lambda g: float(solve_pooled_oracle_alpha(g["e_hr_p6"].to_numpy(), g["e_hh_m"].to_numpy())[0]))
                dr_14 = sub.groupby("drug").apply(lambda g: float(solve_pooled_oracle_alpha(g[f"{ref_tag}_de50_e_hr"].to_numpy(), g[f"{ref_tag}_de50_e_hh"].to_numpy())[0]))
                dr_6 = sub.groupby("drug").apply(lambda g: float(solve_pooled_oracle_alpha(g["e_hr_p6"].to_numpy(), g["e_hh_m"].to_numpy())[0]))

                r_cl, p_cl = _safe_spearman(cl_6.to_numpy(), cl_14.to_numpy())
                r_dr, p_dr = _safe_spearman(dr_6.to_numpy(), dr_14.to_numpy())
                r_cd, p_cd = _safe_spearman(sub["a_cd_p6truth"].to_numpy(), sub[f"{ref_tag}_de50_alpha_oracle"].to_numpy())
                summary[f"all48_p14pred_p6truth_vs_p14truth_{ref_tag}"] = {
                    "n_matched_groups": int(len(sub)),
                    "n_lines": int(len(cl_6)),
                    "n_drugs": int(len(dr_6)),
                    "spearman_context_alpha": r_cl,
                    "p_context_alpha": p_cl,
                    "spearman_drug_alpha": r_dr,
                    "p_drug_alpha": p_dr,
                    "spearman_group_alpha": r_cd,
                    "p_group_alpha": p_cd,
                }
                for cl in cl_6.index:
                    pair_rows.append({"kind": "all48_context_p6truth", "ref_tag": ref_tag, "key": cl, "alpha_p6": float(cl_6[cl]), "alpha_p14": float(cl_14[cl])})
                for dr in dr_6.index:
                    pair_rows.append({"kind": "all48_drug_p6truth", "ref_tag": ref_tag, "key": dr, "alpha_p6": float(dr_6[dr]), "alpha_p14": float(dr_14[dr])})

    return pd.DataFrame(pair_rows), summary


def analyze_cross_model_sec6_oracles() -> pd.DataFrame:
    """Compute Stage 1 Oracle hierarchy across ALL 8 models from Section 6 caches (Ref A = Exact-Add)."""
    rows = []
    cohorts = [
        ("tahoe_rep_p14", [SEC6_CACHE / "tahoe_rep_split2_s1327"], True),
        ("tahoe_clean3_5fold_ood", [SEC6_CACHE / f"tahoe_clean3_{sp}_s1327" for sp in ("split", "split2", "split3", "split4", "split5")], False),
    ]
    models = ["celldrift", "celldrift_anchor", "celldrift_ungated_anchor", "scgen", "cellot", "cellflow", "crisp", "chemcpa", "prnet", "squidiff"]

    for cname, dirs, filter_p14 in cohorts:
        for m in models:
            e_rr_l, e_hh_l, e_hr_l, ct_l, dr_l, unseen_l = [], [], [], [], [], []
            ok = True
            for d in dirs:
                p_npz = d / f"pred_ood_{m}.npz"
                if not p_npz.exists():
                    ok = False
                    break
                df_g = pd.read_csv(d / "groups_ood.csv")
                tz = np.load(d / "truth_ood.npz")
                pz = np.load(p_npz)
                mu_ctrl = tz["mu_ctrl"]
                mu_true = tz["mu_true"]
                q_ref = mu_ctrl + tz["delta_add_exact"]
                q_mod = pz["mu_pred"]
                idx_de = tz["idx_de50"]
                mask = (df_g["plate_num"] == 14).to_numpy() if (filter_p14 and "plate_num" in df_g.columns) else np.ones(len(df_g), dtype=bool)
                idxs = np.flatnonzero(mask)
                for i in idxs:
                    de = idx_de[i]
                    de = de[de >= 0]
                    rh = q_mod[i, de] - q_ref[i, de]
                    rt = mu_true[i, de] - q_ref[i, de]
                    e_rr_l.append(float(np.mean(rt ** 2)))
                    e_hh_l.append(float(np.mean(rh ** 2)))
                    e_hr_l.append(float(np.mean(rh * rt)))
                ct_l.extend(df_g.loc[mask, "cell_type"].astype(str).tolist())
                dr_l.extend(df_g.loc[mask, "drug"].astype(str).tolist())
                unseen_l.extend(df_g.loc[mask, "is_unseen_organ"].to_numpy(dtype=bool).tolist())
            if not ok or not e_rr_l:
                continue
            e_rr = np.asarray(e_rr_l)
            e_hh = np.asarray(e_hh_l)
            e_hr = np.asarray(e_hr_l)
            unseen_arr = np.asarray(unseen_l)
            sub_specs = [("all", np.ones(len(e_rr), dtype=bool))]
            if unseen_arr.any() and (~unseen_arr).any():
                sub_specs.extend([("seen", ~unseen_arr), ("unseen", unseen_arr)])
            for sname, sm in sub_specs:
                hier = compute_oracle_hierarchy(
                    e_rr[sm], e_hh[sm], e_hr[sm],
                    contexts=[ct_l[i] for i in np.flatnonzero(sm)],
                    drugs=[dr_l[i] for i in np.flatnonzero(sm)],
                )
                for lvl in ("ungated_one", "oracle_global", "oracle_context", "oracle_drug", "oracle_context_drug"):
                    rows.append({
                        "cohort": cname,
                        "model": m,
                        "subset": sname,
                        "oracle_level": lvl,
                        "n_groups": int(sm.sum()),
                        "mse_de50": hier[lvl]["mse_mean"],
                        "alpha_mean": hier[lvl]["alpha_mean"],
                        "neg_transfer_rate": hier[lvl]["neg_transfer_rate"],
                        "gain_vs_ungated": hier[lvl]["gain_vs_ungated"],
                        "headroom_vs_global": float(hier["oracle_global"]["mse_mean"] - hier[lvl]["mse_mean"]),
                    })
    return pd.DataFrame(rows)


def analyze_reliability_features(cohort_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Stage 2 (Section 5): Systematic feature predictive power across all 5 scopes and 5 targets."""
    rows = []

    for ref_tag, ref_label in (("refA", "Exact-Add"), ("refB", "PertLift Strict Shared")):
        pred_cols = [f"refA_{c}" if ref_tag == "refA" else c for c in PRED_FEATS_B]
        feat_groups = [
            ("cellular_scgpt", CELLULAR_SCGPT_FEATS),
            ("cellular_expr", CELLULAR_EXPR_FEATS),
            ("cellular_dist", CELLULAR_DIST_FEATS),
            ("drug", DRUG_FEATS),
            ("prediction", pred_cols),
        ]

        # Precompute context-level pooled targets for Scope 1, 2, 3 (avoiding pseudoreplication for context features!)
        cl_records = []
        for ct, sub in df.groupby("cell_type", observed=True):
            e_rr = sub[f"{ref_tag}_de50_e_rr"].to_numpy()
            e_hh = sub[f"{ref_tag}_de50_e_hh"].to_numpy()
            e_hr = sub[f"{ref_tag}_de50_e_hr"].to_numpy()
            a_pool = float(solve_pooled_oracle_alpha(e_hr, e_hh)[0])
            m_ung = float(sub[f"{ref_tag}_de50_mse_full"].mean())
            m_pool = float(np.mean(eval_alpha_mse(e_rr, e_hh, e_hr, a_pool)))
            rec = {
                "cell_type": ct,
                "is_unseen_organ": bool(sub["is_unseen_organ"].iloc[0]),
                "alpha_oracle": a_pool,
                "alignment": float(sub[f"{ref_tag}_de50_alignment"].mean()),
                "excess_mse": float(sub[f"{ref_tag}_de50_excess_mse"].mean()),
                "neg_transfer": float(sub[f"{ref_tag}_de50_neg_transfer"].mean()),
                "shrink_gain": float(m_ung - m_pool),
            }
            for _, flist in feat_groups:
                for f in flist:
                    if f in sub.columns:
                        rec[f] = float(sub[f].mean())
            cl_records.append(rec)
        df_cl = pd.DataFrame(cl_records)

        # Group-level target column names
        tgt_map = {
            "alpha_oracle": f"{ref_tag}_de50_alpha_oracle",
            "alignment": f"{ref_tag}_de50_alignment",
            "excess_mse": f"{ref_tag}_de50_excess_mse",
            "neg_transfer": f"{ref_tag}_de50_neg_transfer",
            "shrink_gain": f"{ref_tag}_de50_shrink_gain",
        }

        has_both = df["is_unseen_organ"].any() and (~df["is_unseen_organ"]).any()
        scopes = [("all", np.ones(len(df), dtype=bool), np.ones(len(df_cl), dtype=bool))]
        if has_both:
            scopes.append(("seen_only", (~df["is_unseen_organ"]).to_numpy(), (~df_cl["is_unseen_organ"]).to_numpy()))
            scopes.append(("unseen_only", df["is_unseen_organ"].to_numpy(), df_cl["is_unseen_organ"].to_numpy()))

        for fgroup, flist in feat_groups:
            is_ctx_feat = fgroup.startswith("cellular_")
            for feat in flist:
                if feat not in df.columns:
                    continue
                # OOD identification AUROC (distinguishing Seen vs Unseen organ — Section 5.4!)
                ood_auroc = _safe_auroc(df_cl["is_unseen_organ"].to_numpy(), df_cl[feat].to_numpy()) if has_both else np.nan

                # Scopes 1-3: All / Seen-only / Unseen-only
                for sc_name, g_mask, cl_mask in scopes:
                    sub_g = df.loc[g_mask]
                    sub_cl = df_cl.loc[cl_mask]
                    for tname, tcol in tgt_map.items():
                        # Group-level Spearman
                        r_g, p_g = _safe_spearman(sub_g[feat].to_numpy(), sub_g[tcol].to_numpy(dtype=float))
                        # Context-level Spearman (essential for cellular context features!)
                        r_cl, p_cl = _safe_spearman(sub_cl[feat].to_numpy(), sub_cl[tname].to_numpy(dtype=float))
                        auroc_nt = _safe_auroc(sub_g[tcol].to_numpy(dtype=int), sub_g[feat].to_numpy()) if tname == "neg_transfer" else np.nan
                        rows.append({
                            "cohort": cohort_name,
                            "ref_tag": ref_tag,
                            "ref_label": ref_label,
                            "feature_group": fgroup,
                            "feature": feat,
                            "scope": sc_name,
                            "target": tname,
                            "spearman_group": r_g,
                            "p_group": p_g,
                            "spearman_context_pooled": r_cl,
                            "p_context_pooled": p_cl,
                            "neg_transfer_auroc": auroc_nt,
                            "ood_organ_auroc": ood_auroc,
                            "n_groups": int(len(sub_g)),
                            "n_contexts": int(len(sub_cl)),
                        })

                # Scope 4: Fixed drug -> across contexts (median Spearman across drugs + Wilcoxon p)
                if not fgroup == "drug":
                    for tname in ("alpha_oracle", "alignment", "excess_mse", "shrink_gain"):
                        tcol = tgt_map[tname]
                        rs = []
                        for _, sub_d in df.groupby("drug", observed=True):
                            if len(sub_d) < 6:
                                continue
                            r, _ = _safe_spearman(sub_d[feat].to_numpy(), sub_d[tcol].to_numpy(dtype=float))
                            if np.isfinite(r):
                                rs.append(r)
                        if len(rs) >= 5:
                            rs_arr = np.asarray(rs)
                            try:
                                p_w = float(sp_stats.wilcoxon(rs_arr).pvalue)
                            except Exception:
                                p_w = np.nan
                            rows.append({
                                "cohort": cohort_name,
                                "ref_tag": ref_tag,
                                "ref_label": ref_label,
                                "feature_group": fgroup,
                                "feature": feat,
                                "scope": "within_drug_across_contexts",
                                "target": tname,
                                "spearman_group": float(np.median(rs_arr)),
                                "p_group": p_w,
                                "spearman_context_pooled": float(np.mean(rs_arr)),
                                "p_context_pooled": float(np.mean(rs_arr > 0)),
                                "neg_transfer_auroc": np.nan,
                                "ood_organ_auroc": ood_auroc,
                                "n_groups": int(len(rs_arr)),
                                "n_contexts": int(df["cell_type"].nunique()),
                            })

                # Scope 5: Fixed context -> across drugs (median Spearman across contexts + Wilcoxon p)
                if not is_ctx_feat:
                    for tname in ("alpha_oracle", "alignment", "excess_mse", "shrink_gain"):
                        tcol = tgt_map[tname]
                        rs = []
                        for _, sub_c in df.groupby("cell_type", observed=True):
                            if len(sub_c) < 6:
                                continue
                            r, _ = _safe_spearman(sub_c[feat].to_numpy(), sub_c[tcol].to_numpy(dtype=float))
                            if np.isfinite(r):
                                rs.append(r)
                        if len(rs) >= 5:
                            rs_arr = np.asarray(rs)
                            try:
                                p_w = float(sp_stats.wilcoxon(rs_arr).pvalue)
                            except Exception:
                                p_w = np.nan
                            rows.append({
                                "cohort": cohort_name,
                                "ref_tag": ref_tag,
                                "ref_label": ref_label,
                                "feature_group": fgroup,
                                "feature": feat,
                                "scope": "within_context_across_drugs",
                                "target": tname,
                                "spearman_group": float(np.median(rs_arr)),
                                "p_group": p_w,
                                "spearman_context_pooled": float(np.mean(rs_arr)),
                                "p_context_pooled": float(np.mean(rs_arr > 0)),
                                "neg_transfer_auroc": np.nan,
                                "ood_organ_auroc": ood_auroc,
                                "n_groups": int(len(rs_arr)),
                                "n_contexts": int(len(rs_arr)),
                            })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--include-sciplex", action="store_true")
    args = ap.parse_args()

    out_tables = RES_DIR / "tables"
    out_diag = RES_DIR / "diagnostics"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_diag.mkdir(parents=True, exist_ok=True)

    all_oracle, all_vd, all_bd, all_feat = [], [], [], []
    subspace_all = {}
    cross_plate_summary = {}

    # 1. Priority 1: tahoe_rep:split2 (Plate 14 = 39 seen + 9 unseen, plus full P6+P14 for cross-plate)
    p14_dir = SEC7_CACHE / f"tahoe_rep_split2_s{args.seed}"
    if p14_dir.exists():
        df_rep_all = pd.read_parquet(p14_dir / "features.parquet")
        vec_rep = dict(np.load(p14_dir / "vectors.npz")) if (p14_dir / "vectors.npz").exists() else None
        df_p14 = df_rep_all[df_rep_all["plate_num"] == 14].reset_index(drop=True)
        subsets_p14 = {
            "all": np.ones(len(df_p14), dtype=bool),
            "seen": (~df_p14["is_unseen_organ"]).to_numpy(),
            "unseen": df_p14["is_unseen_organ"].to_numpy(),
        }
        o1, vd1, bd1, ss1 = analyze_cohort_oracle("tahoe_rep_p14", df_p14, vec_rep, subsets_p14)
        all_oracle.append(o1)
        all_vd.append(vd1)
        all_bd.append(bd1)
        subspace_all.update(ss1)
        all_feat.append(analyze_reliability_features("tahoe_rep_p14", df_p14))

        df_cp, cp_sum = analyze_cross_plate_consistency(df_rep_all, vec_rep)
        cross_plate_summary.update(cp_sum)
        df_cp.to_csv(out_tables / "phase1_cross_plate_consistency_pairs.csv", index=False)

    # 2. Priority 2: tahoe_clean3 5-fold Leave-Organ-Out (all 9 organs, 11,758 OOD groups)
    c3_dfs = []
    for sp in ("split", "split2", "split3", "split4", "split5"):
        cd = SEC7_CACHE / f"tahoe_clean3_{sp}_s{args.seed}"
        if cd.exists():
            d_sp = pd.read_parquet(cd / "features.parquet")
            d_sp["fold"] = sp
            c3_dfs.append(d_sp)
    if len(c3_dfs) == 5:
        df_c3 = pd.concat(c3_dfs, ignore_index=True)
        subsets_c3 = {"all": np.ones(len(df_c3), dtype=bool)}
        for sp in ("split", "split2", "split3", "split4", "split5"):
            subsets_c3[sp] = (df_c3["fold"] == sp).to_numpy()
        o2, vd2, bd2, _ = analyze_cohort_oracle("tahoe_clean3_5fold", df_c3, None, subsets_c3)
        all_oracle.append(o2)
        all_vd.append(vd2)
        all_bd.append(bd2)
        all_feat.append(analyze_reliability_features("tahoe_clean3_5fold", df_c3))

    # 3. Optional multi-dose dataset (SciPlex3: 4 doses -> Drug vs Drug-Dose Oracle comparison!)
    if args.include_sciplex:
        sc_dfs = []
        for sp in ("split", "split2", "split3"):
            sd = SEC7_CACHE / f"sciplex3_{sp}_s{args.seed}"
            if sd.exists():
                d_sp = pd.read_parquet(sd / "features.parquet")
                d_sp["fold"] = sp
                sc_dfs.append(d_sp)
        if sc_dfs:
            df_sc = pd.concat(sc_dfs, ignore_index=True)
            o3, vd3, bd3, _ = analyze_cohort_oracle("sciplex3_3fold", df_sc, None, {"all": np.ones(len(df_sc), dtype=bool)})
            all_oracle.append(o3)
            all_vd.append(vd3)
            all_bd.append(bd3)
            all_feat.append(analyze_reliability_features("sciplex3_3fold", df_sc))

    # 4. Cross-architecture Oracle decomposition across all Section 6 baselines (Ref A = Exact-Add)
    df_cm = analyze_cross_model_sec6_oracles()
    df_cm.to_csv(out_tables / "phase1_cross_model_oracle_hierarchy.csv", index=False)

    df_oracle = pd.concat(all_oracle, ignore_index=True) if all_oracle else pd.DataFrame()
    df_vd = pd.concat(all_vd, ignore_index=True) if all_vd else pd.DataFrame()
    df_bd = pd.concat(all_bd, ignore_index=True) if all_bd else pd.DataFrame()
    df_feat = pd.concat(all_feat, ignore_index=True) if all_feat else pd.DataFrame()

    df_oracle.to_csv(out_tables / "phase1_oracle_hierarchy.csv", index=False)
    df_vd.to_csv(out_tables / "phase1_variance_decomposition.csv", index=False)
    df_bd.to_csv(out_tables / "phase1_oracle_breakdowns.csv", index=False)
    df_feat.to_csv(out_tables / "phase1_feature_predictive_analysis.csv", index=False)

    diag_json = {
        "subspace_oracle_diagnostic": subspace_all,
        "cross_plate_consistency": cross_plate_summary,
    }
    with open(out_diag / "phase1_diagnostics.json", "w") as f:
        json.dump(diag_json, f, indent=2)

    # Print crisp executive summary to stdout
    print("\n================ PHASE 1: ORACLE RELIABILITY DECOMPOSITION ================", flush=True)
    for (coh, ref), sub in df_oracle[df_oracle["subset"].isin(["all", "seen", "unseen"])].groupby(["cohort", "ref_tag"]):
        print(f"\n--- {coh} | {ref} ---")
        piv = sub.pivot_table(index="oracle_level", columns="subset", values=["mse_de50", "alpha_mean", "headroom_vs_global"])
        order = [k for k in ("shared_zero", "ungated_one", "oracle_global", "oracle_context", "oracle_drug", "oracle_drug_dose", "oracle_context_drug") if k in piv.index]
        print(piv.loc[order].round(5).to_string())

    print("\n================ VARIANCE DECOMPOSITION OF alpha_{c,d} ================", flush=True)
    print(df_vd[df_vd["subset"].isin(["all", "seen", "unseen"])][["cohort", "subset", "ref_tag", "weighting", "r2_context_marginal", "r2_drug_marginal", "r2_additive_joint", "r2_context_unique", "r2_drug_unique", "r2_interaction_residual"]].round(4).to_string(index=False))

    print("\n================ CROSS-PLATE CONSISTENCY ================", flush=True)
    print(json.dumps(cross_plate_summary, indent=2))
    print("\n================ SUBSPACE ORACLE (DIAGNOSTIC ONLY) ================", flush=True)
    print(json.dumps(subspace_all, indent=2))

    # Print top feature correlations for alpha_oracle (Ref B, P14 & Clean3)
    print("\n================ TOP RELIABILITY FEATURES (Ref B, target=alpha_oracle) ================", flush=True)
    for coh in df_feat["cohort"].unique():
        sub = df_feat[(df_feat["cohort"] == coh) & (df_feat["ref_tag"] == "refB") & (df_feat["target"] == "alpha_oracle") & (df_feat["scope"].isin(["all", "unseen_only", "within_drug_across_contexts", "within_context_across_drugs"]))]
        print(f"\n--- {coh} ---")
        for sc, ssc in sub.groupby("scope"):
            top = ssc.reindex(ssc["spearman_context_pooled" if sc in ("all", "unseen_only") and coh == "tahoe_rep_p14" else "spearman_group"].abs().sort_values(ascending=False).index).head(8)
            print(f"  [{sc}]")
            for _, r in top.iterrows():
                print(f"    {r['feature']:30s} ({r['feature_group']:14s}) | rho_grp={r['spearman_group']:+.3f} (p={r['p_group']:.4g}) | rho_ctx={r['spearman_context_pooled']:+.3f} | ood_AUROC={r['ood_organ_auroc']:.3f}")


if __name__ == "__main__":
    main()
