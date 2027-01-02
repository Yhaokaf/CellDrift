#!/usr/bin/env python3
"""Evaluate all 18+ Section 10 reliability gates, strong controls, Version I vs II, loss/panel
ablations, 4-type permutation tests, paired bootstrap CIs, and Section 14 post-hoc Flow diagnostics.

Strictly separates:
  - Formal zero-leakage OOC-calibrated deployable methods (calibrated strictly on inner OOC data)
  - Retrospective diagnostic Oracles (never ranked among deployable methods)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats as sp_stats
import torch
from geomloss import SamplesLoss

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "scripts" / "baseline"
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import CellDriftModel, DATASET_PRESETS, load_dataset_and_drugs  # noqa: E402
from celldrift.metrics import PerturbationEvaluator, safe_pearson, safe_r2, safe_spearman  # noqa: E402
from celldrift.reliability import (  # noqa: E402
    compute_oracle_hierarchy,
    eval_alpha_mse,
    output_space_shrinkage,
    predict_internal_gated,
    solve_pooled_oracle_alpha,
)
from celldrift.transport import exact_mean_transport  # noqa: E402
from common import resolve_data_paths  # noqa: E402
from protocol import RESULTS, contract, verify  # noqa: E402
from train_reliability_calibrator import (  # noqa: E402
    EXPR_DIST_COL,
    attach_drug_ooc_val_features,
    train_all_calibrators_on_ooc,
)


def _interp_internal_mse(alpha: np.ndarray, grid_a: np.ndarray, grid_m: np.ndarray) -> np.ndarray:
    K = len(grid_a)
    pos = np.clip(alpha, 0.0, 1.0) * (K - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, K - 2)
    fr = pos - i0
    ri = np.arange(len(alpha))
    return (1.0 - fr) * grid_m[ri, i0] + fr * grid_m[ri, i0 + 1]


def _full_vector_metrics(
    q_ref: np.ndarray,
    q_full: np.ndarray,
    mu_ctrl: np.ndarray,
    mu_true: np.ndarray,
    idx_de50: np.ndarray,
    alpha: np.ndarray,
    override_q: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Vectorized exact per-group DE50 & all-gene metrics (100x faster than Python-loop spearmanr)."""
    q_cal = override_q if override_q is not None else output_space_shrinkage(q_ref, q_full, alpha[:, None])
    mse_all = np.mean((q_cal - mu_true) ** 2, axis=1)

    valid = idx_de50 >= 0
    idx_safe = np.where(valid, idx_de50, 0)
    yt = np.take_along_axis(mu_true, idx_safe, axis=1).astype(np.float64)
    yp = np.take_along_axis(q_cal, idx_safe, axis=1).astype(np.float64)
    yc = np.take_along_axis(mu_ctrl, idx_safe, axis=1).astype(np.float64)
    td = yt - yc
    pd_ = yp - yc

    if bool(np.all(valid)):
        # Fast exact vectorized path (all rows have exact 50 valid DEGs)
        diff = yt - yp
        mse_de = np.mean(diff * diff, axis=1)
        yt_c = yt - yt.mean(axis=1, keepdims=True)
        ss_tot = np.sum(yt_c * yt_c, axis=1)
        ss_res = np.sum(diff * diff, axis=1)
        r2_raw = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)
        r2_clip = np.maximum(r2_raw, 0.0)

        # Vectorized Pearson delta
        td_c = td - td.mean(axis=1, keepdims=True)
        pd_c = pd_ - pd_.mean(axis=1, keepdims=True)
        num_p = np.sum(td_c * pd_c, axis=1)
        den_p = np.sqrt(np.sum(td_c * td_c, axis=1) * np.sum(pd_c * pd_c, axis=1))
        pr_d = np.where(den_p > 1e-12, num_p / np.maximum(den_p, 1e-12), 0.0)

        # Tie-exact vectorized Spearman delta via scipy.stats.rankdata(axis=1)
        rt = sp_stats.rankdata(td, axis=1)
        rp = sp_stats.rankdata(pd_, axis=1)
        rt_c = rt - rt.mean(axis=1, keepdims=True)
        rp_c = rp - rp.mean(axis=1, keepdims=True)
        num_s = np.sum(rt_c * rp_c, axis=1)
        den_s = np.sqrt(np.sum(rt_c * rt_c, axis=1) * np.sum(rp_c * rp_c, axis=1))
        sp_d = np.where(den_s > 1e-12, num_s / np.maximum(den_s, 1e-12), 0.0)

        sign_a = np.mean(np.sign(td) == np.sign(pd_), axis=1)
    else:
        N_g = len(mu_true)
        mse_de = np.zeros(N_g, dtype=np.float64)
        r2_raw = np.zeros(N_g, dtype=np.float64)
        r2_clip = np.zeros(N_g, dtype=np.float64)
        pr_d = np.zeros(N_g, dtype=np.float64)
        sp_d = np.zeros(N_g, dtype=np.float64)
        sign_a = np.zeros(N_g, dtype=np.float64)
        for i in range(N_g):
            de = idx_de50[i]
            de = de[de >= 0]
            yti, ypi = mu_true[i, de], q_cal[i, de]
            mse_de[i] = float(np.mean((yti - ypi) ** 2))
            r2v = safe_r2(yti, ypi)
            r2_raw[i], r2_clip[i] = r2v, max(r2v, 0.0)
            tdi, pdi = yti - mu_ctrl[i, de], ypi - mu_ctrl[i, de]
            pr_d[i] = safe_pearson(tdi, pdi)
            sp_d[i] = safe_spearman(tdi, pdi)
            sign_a[i] = float(np.mean(np.sign(tdi) == np.sign(pdi)))

    return {
        "mse_de50": mse_de,
        "mse_all": mse_all,
        "r2_de50_raw": r2_raw,
        "r2_de50_clipped": r2_clip,
        "pr_delta_de50": pr_d,
        "sp_delta_de50": sp_d,
        "sign_acc_de50": sign_a,
    }


def _four_type_permutations(
    alpha: np.ndarray,
    df_test: pd.DataFrame,
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    version: str = "output_space",
    grid_a: Optional[np.ndarray] = None,
    grid_m: Optional[np.ndarray] = None,
    n_perm: int = 1000,
    seed: int = 1327,
) -> Dict[str, float]:
    """Run all 4 required permutation tests (Section 13):
      1. Global permutation (permute across all contexts/groups)
      2. Within-seen permutation (permute only among seen-organ groups)
      3. Within-unseen permutation (permute only among unseen-organ groups)
      4. Within-drug permutation (permute contexts within each drug)
    """
    rng = np.random.default_rng(seed)

    def _eval(a_v: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        if mask is not None:
            if version == "internal" and grid_a is not None and grid_m is not None:
                return float(np.mean(_interp_internal_mse(a_v[mask], grid_a, grid_m[mask])))
            return float(np.mean(eval_alpha_mse(e_rr[mask], e_hh[mask], e_hr[mask], a_v[mask])))
        if version == "internal" and grid_a is not None and grid_m is not None:
            return float(np.mean(_interp_internal_mse(a_v, grid_a, grid_m)))
        return float(np.mean(eval_alpha_mse(e_rr, e_hh, e_hr, a_v)))

    obs_all = _eval(alpha)
    n = len(alpha)
    unseen_m = df_test["is_unseen_organ"].to_numpy(dtype=bool)
    seen_m = ~unseen_m

    # 1. Global permutation
    null_glob = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        a_p = alpha[rng.permutation(n)]
        null_glob[b] = _eval(a_p)
    p_glob = float((1 + np.sum(null_glob <= obs_all)) / (n_perm + 1))

    # 2. Within-seen permutation (evaluated on seen subset)
    p_seen = np.nan
    null_seen_mean = np.nan
    if seen_m.sum() >= 10:
        s_idx = np.flatnonzero(seen_m)
        obs_s = _eval(alpha, seen_m)
        ns = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            a_p = alpha.copy()
            a_p[s_idx] = alpha[rng.permutation(s_idx)]
            ns[b] = _eval(a_p, seen_m)
        p_seen = float((1 + np.sum(ns <= obs_s)) / (n_perm + 1))
        null_seen_mean = float(np.mean(ns))

    # 3. Within-unseen permutation (evaluated on unseen subset)
    p_unseen = np.nan
    null_unseen_mean = np.nan
    if unseen_m.sum() >= 10:
        u_idx = np.flatnonzero(unseen_m)
        obs_u = _eval(alpha, unseen_m)
        nu = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            a_p = alpha.copy()
            a_p[u_idx] = alpha[rng.permutation(u_idx)]
            nu[b] = _eval(a_p, unseen_m)
        p_unseen = float((1 + np.sum(nu <= obs_u)) / (n_perm + 1))
        null_unseen_mean = float(np.mean(nu))

    # 4. Within-drug permutation (permute alpha across contexts inside each drug)
    drug_groups = [np.flatnonzero((df_test["drug"] == d).to_numpy()) for d in df_test["drug"].unique()]
    drug_groups = [g for g in drug_groups if len(g) >= 2]
    null_wd = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        a_p = alpha.copy()
        for g in drug_groups:
            a_p[g] = alpha[rng.permutation(g)]
        null_wd[b] = _eval(a_p)
    p_wd = float((1 + np.sum(null_wd <= obs_all)) / (n_perm + 1))

    return {
        "perm_p_global": p_glob,
        "perm_null_global_mse": float(np.mean(null_glob)),
        "perm_p_within_seen": p_seen,
        "perm_null_seen_mse": null_seen_mean,
        "perm_p_within_unseen": p_unseen,
        "perm_null_unseen_mse": null_unseen_mean,
        "perm_p_within_drug": p_wd,
        "perm_null_within_drug_mse": float(np.mean(null_wd)),
    }


def _cluster_bootstrap_diff(
    mse_base: np.ndarray,
    mse_cand: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 1327,
) -> Tuple[float, float, float]:
    """Paired cluster bootstrap CI for gain = mean(mse_base - mse_cand) (>0 means cand beats base)."""
    diff = np.asarray(mse_base, dtype=np.float64) - np.asarray(mse_cand, dtype=np.float64)
    codes, uniq = pd.factorize(cluster_ids, sort=False)
    K = len(uniq)
    if K < 2:
        m = float(np.mean(diff))
        return m, m, m
    c_sums = np.bincount(codes, weights=diff, minlength=K)
    c_cnts = np.bincount(codes, minlength=K).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_boot, K))
    boot = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def evaluate_suite_on_split(
    dataset: str,
    split_key: str,
    seed: int,
    df_test: pd.DataFrame,
    df_cal: pd.DataFrame,
    vec_npz: Optional[Dict[str, np.ndarray]] = None,
    test_film_npz: Optional[Dict[str, np.ndarray]] = None,
    cal_film_npz: Optional[Dict[str, np.ndarray]] = None,
    ref_tag: str = "refB",
    panel: str = "de50",
    version: str = "output_space",
    loss_type: str = "direct_risk",
    regime_filter: str = "all",
    n_perm: int = 1000,
    compute_vec_metrics: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Train calibrators strictly on `df_cal` and evaluate all 18+ methods on `df_test`."""
    df_cal, df_test = attach_drug_ooc_val_features(df_cal, df_test, ref_tag=ref_tag, panel=panel)

    cal_ga, cal_gm = None, None
    tst_ga, tst_gm = None, None
    gkey = {"de50": "mse_de", "top500": "mse_top500", "all": "mse_all"}[panel]
    if version == "internal" and cal_film_npz is not None and test_film_npz is not None:
        cal_ga, cal_gm = cal_film_npz["grid_alphas"], cal_film_npz[gkey]
        tst_ga, tst_gm = test_film_npz["grid_alphas"], test_film_npz[gkey]

    bundle = train_all_calibrators_on_ooc(
        df_cal=df_cal,
        ref_tag=ref_tag,
        panel=panel,
        loss_type=loss_type,
        version=version,
        internal_grid_alphas=cal_ga,
        internal_grid_mses=cal_gm,
        regime_filter=regime_filter,
        seed=seed,
    )

    e_rr = df_test[f"{ref_tag}_{panel}_e_rr"].to_numpy(dtype=np.float64)
    e_hh = df_test[f"{ref_tag}_{panel}_e_hh"].to_numpy(dtype=np.float64)
    e_hr = df_test[f"{ref_tag}_{panel}_e_hr"].to_numpy(dtype=np.float64)
    e_rr_all = df_test[f"{ref_tag}_all_e_rr"].to_numpy(dtype=np.float64)
    e_hh_all = df_test[f"{ref_tag}_all_e_hh"].to_numpy(dtype=np.float64)
    e_hr_all = df_test[f"{ref_tag}_all_e_hr"].to_numpy(dtype=np.float64)

    # Diagnostic Oracles on outer test (STRICTLY marked `is_oracle=True`, never ranked!)
    hier = compute_oracle_hierarchy(
        e_rr, e_hh, e_hr,
        contexts=df_test["cell_type"].astype(str).tolist(),
        drugs=df_test["drug"].astype(str).tolist(),
        drug_doses=df_test["drug_dose"].astype(str).tolist(),
    )

    # Collect alpha vectors for ALL methods (Section 10)
    methods: List[Tuple[str, str, bool, np.ndarray]] = []
    # (method_name, category, is_oracle, alpha_vec)
    n_t = len(df_test)
    methods.append(("naive_additive", "reference", False, np.full(n_t, np.nan)))
    methods.append(("exact_add", "reference", False, np.full(n_t, np.nan)))
    methods.append(("shared_strict_only", "baseline", False, np.zeros(n_t)))
    methods.append(("ungated_full", "baseline", False, np.ones(n_t)))
    methods.append(("orig_scgpt_gate_tau25", "baseline", False, df_test["alpha_orig_model"].to_numpy(dtype=np.float64)))
    a_expr_orig = np.exp(-bundle["val_tuned_expr_tau"] * np.maximum(df_test[EXPR_DIST_COL].to_numpy(dtype=np.float64), 0.0))
    methods.append(("orig_expr_pca_gate", "baseline", False, a_expr_orig))
    methods.append(("val_tuned_best_const", "baseline", False, np.full(n_t, bundle["val_tuned_const"])))

    for gname, cp in bundle["fitted_gates"].items():
        a_pred = cp.predict_alpha(df_test)
        methods.append((gname, "calibrated", False, a_pred))

    # Shuffled & Inverted controls of our primary adaptive gates (A3_dual_distance & A4_drug_aware)
    rng_shuf = np.random.default_rng(seed + 999)
    for src_gate in ("A3_dual_distance", "A4_drug_aware"):
        if src_gate in bundle["fitted_gates"]:
            a_src = bundle["fitted_gates"][src_gate].predict_alpha(df_test)
            methods.append((f"shuffled_{src_gate}", "negative_control", False, a_src[rng_shuf.permutation(n_t)]))
            # Reverse-rank inversion preserving exact marginal distribution of alpha
            order = np.argsort(a_src)
            a_inv = np.empty_like(a_src)
            a_inv[order] = a_src[order[::-1]]
            methods.append((f"inverted_{src_gate}", "negative_control", False, a_inv))

    # Diagnostic Oracles
    methods.append(("oracle_global", "oracle", True, hier["oracle_global"]["alpha"]))
    methods.append(("oracle_context", "oracle", True, hier["oracle_context"]["alpha"]))
    methods.append(("oracle_drug", "oracle", True, hier["oracle_drug"]["alpha"]))
    methods.append(("oracle_context_drug", "oracle", True, hier["oracle_context_drug"]["alpha"]))

    # Pre-slice vectors for exact PrDelta/R2/SignAcc if available
    has_vec = compute_vec_metrics and (vec_npz is not None) and (panel == "de50")
    if has_vec:
        idx_rows = df_test["group_idx"].to_numpy(dtype=int)
        q_ref_key = "q_exact_add" if ref_tag == "refA" else "q_shared_strict"
        q_ref_sub = vec_npz[q_ref_key][idx_rows]
        q_full_sub = vec_npz["q_full_ungated"][idx_rows]
        q_orig_sub = vec_npz["q_orig_gated"][idx_rows]
        q_clip_sub = vec_npz["q_clip_add"][idx_rows]
        q_ex_sub = vec_npz["q_exact_add"][idx_rows]
        mu_ctrl_sub = vec_npz["mu_ctrl"][idx_rows]
        mu_true_sub = vec_npz["mu_true"][idx_rows]
        idx_de_sub = vec_npz["idx_de50"][idx_rows]

    # Reference MSE arrays for Adaptive Gain & Oracle Gap Closed
    a_const = np.full(n_t, bundle["val_tuned_const"])
    mse_const = (
        _interp_internal_mse(a_const, tst_ga, tst_gm)
        if (version == "internal" and tst_ga is not None and tst_gm is not None)
        else eval_alpha_mse(e_rr, e_hh, e_hr, a_const)
    )
    mse_orc_cd = hier["oracle_context_drug"]["mse_per_group"]
    mse_orc_ctx = hier["oracle_context"]["mse_per_group"]
    a_orc_cd = hier["oracle_context_drug"]["alpha"]

    unseen_m = df_test["is_unseen_organ"].to_numpy(dtype=bool)
    subsets = [("all", np.ones(n_t, dtype=bool))]
    if unseen_m.any() and (~unseen_m).any():
        subsets.extend([("seen", ~unseen_m), ("unseen", unseen_m)])
    if "regime" in df_test.columns and df_test["regime"].nunique() > 1:
        for reg in sorted(df_test["regime"].astype(str).unique()):
            rm = (df_test["regime"].astype(str) == reg).to_numpy()
            if rm.sum() >= 5:
                subsets.append((f"regime_{reg}", rm))

    align_arr = df_test[f"{ref_tag}_{panel}_alignment"].to_numpy(dtype=np.float64)

    summary_rows = []
    per_group_out = pd.DataFrame({
        "dataset": dataset,
        "split": split_key,
        "seed": seed,
        "comb": df_test["comb"].values,
        "cell_type": df_test["cell_type"].values,
        "cell_line": df_test["cell_line"].values,
        "organ": df_test["organ"].values,
        "is_unseen_organ": df_test["is_unseen_organ"].values,
        "drug": df_test["drug"].values,
        "regime": df_test["regime"].values,
        "alpha_oracle_cd": a_orc_cd,
        "mse_oracle_cd": mse_orc_cd,
        "mse_ref": e_rr,
    })
    perm_rows = []

    for mname, cat, is_orc, a_vec in methods:
        # Compute per-group MSE under requested version
        if mname == "naive_additive":
            mse_grp = df_test["clip_add_mse_de50"].to_numpy(dtype=np.float64) if panel == "de50" else df_test["clip_add_mse_all"].to_numpy(dtype=np.float64)
            mse_all_grp = df_test["clip_add_mse_all"].to_numpy(dtype=np.float64)
            vec_m = _full_vector_metrics(q_ref_sub, q_full_sub, mu_ctrl_sub, mu_true_sub, idx_de_sub, np.zeros(n_t), override_q=q_clip_sub) if has_vec else None
        elif mname == "exact_add":
            mse_grp = df_test[f"refA_{panel}_mse_ref"].to_numpy(dtype=np.float64)
            mse_all_grp = df_test["refA_all_mse_ref"].to_numpy(dtype=np.float64)
            vec_m = _full_vector_metrics(q_ref_sub, q_full_sub, mu_ctrl_sub, mu_true_sub, idx_de_sub, np.zeros(n_t), override_q=q_ex_sub) if has_vec else None
        elif mname == "orig_scgpt_gate_tau25" and version == "internal":
            mse_grp = df_test[{"de50": "orig_gated_mse_de50", "top500": "orig_gated_mse_top500", "all": "orig_gated_mse_all"}[panel]].to_numpy(dtype=np.float64)
            mse_all_grp = df_test["orig_gated_mse_all"].to_numpy(dtype=np.float64)
            vec_m = _full_vector_metrics(q_ref_sub, q_full_sub, mu_ctrl_sub, mu_true_sub, idx_de_sub, a_vec, override_q=q_orig_sub) if has_vec else None
        else:
            if version == "internal" and tst_ga is not None and tst_gm is not None:
                mse_grp = _interp_internal_mse(a_vec, tst_ga, tst_gm)
                mse_all_grp = _interp_internal_mse(a_vec, tst_ga, test_film_npz["mse_all"])
                vec_m = None
            else:
                mse_grp = eval_alpha_mse(e_rr, e_hh, e_hr, a_vec)
                mse_all_grp = eval_alpha_mse(e_rr_all, e_hh_all, e_hr_all, a_vec)
                vec_m = _full_vector_metrics(q_ref_sub, q_full_sub, mu_ctrl_sub, mu_true_sub, idx_de_sub, a_vec) if has_vec else None

        # Store per-group predictions for key methods
        if mname in (
            "shared_strict_only", "ungated_full", "orig_scgpt_gate_tau25", "orig_expr_pca_gate",
            "val_tuned_best_const", "A1_global", "A2_scgpt_cell", "A2_expr_only",
            "A3_dual_distance", "A4_drug_struct_only", "A4_drug_ooc", "A4_pred_only",
            "A4_drug_aware", "A5_factorized", "A6_nonlinear_monotone",
        ):
            per_group_out[f"mse_{mname}"] = mse_grp
            per_group_out[f"alpha_{mname}"] = a_vec

        # Run 4-type permutation tests on adaptive calibrated gates
        if mname in (
            "orig_scgpt_gate_tau25", "orig_expr_pca_gate", "A2_scgpt_cell", "A2_scgpt_centroid",
            "A2_expr_only", "A3_dual_distance", "A4_drug_struct_only", "A4_drug_ooc",
            "A4_pred_only", "A4_drug_aware", "A5_factorized", "A6_nonlinear_monotone",
        ) and n_perm > 0:
            pdict = _four_type_permutations(
                a_vec, df_test, e_rr, e_hh, e_hr, version=version, grid_a=tst_ga, grid_m=tst_gm, n_perm=n_perm, seed=seed
            )
            pdict.update({"dataset": dataset, "split": split_key, "seed": seed, "version": version, "ref_tag": ref_tag, "panel": panel, "method": mname})
            perm_rows.append(pdict)

        for sname, sm in subsets:
            mg = mse_grp[sm]
            ma = mse_all_grp[sm]
            mc = mse_const[sm]
            mocd = mse_orc_cd[sm]
            moctx = mse_orc_ctx[sm]
            rr_s = e_rr[sm]
            av_s = a_vec[sm]
            al_s = align_arr[sm]
            pos_al = al_s > 0.0
            pos_align_overcorr = float(np.mean(mg[pos_al] > rr_s[pos_al])) if pos_al.any() else np.nan

            mean_mse = float(np.mean(mg))
            mean_const = float(np.mean(mc))
            mean_orc_cd = float(np.mean(mocd))
            mean_orc_ctx = float(np.mean(moctx))
            adapt_gain = float(mean_const - mean_mse)
            denom_cd = mean_const - mean_orc_cd
            denom_ctx = mean_const - mean_orc_ctx
            gap_closed_cd = float(adapt_gain / denom_cd) if denom_cd > 1e-5 else np.nan
            gap_closed_ctx = float(adapt_gain / denom_ctx) if denom_ctx > 1e-5 else np.nan

            # Cluster bootstrap CI vs validation-tuned constant (clustered by cell_type and by drug!)
            _, ci_ct_lo, ci_ct_hi = _cluster_bootstrap_diff(mc, mg, df_test.loc[sm, "cell_type"].to_numpy(), n_boot=1000, seed=seed)
            _, ci_dr_lo, ci_dr_hi = _cluster_bootstrap_diff(mc, mg, df_test.loc[sm, "drug"].to_numpy(), n_boot=1000, seed=seed + 1)

            # Drug-level paired win rate vs val_tuned_best_const
            tmp_d = pd.DataFrame({"drug": df_test.loc[sm, "drug"].values, "diff": mc - mg}).groupby("drug")["diff"].mean()
            drug_win_vs_const = float((tmp_d > 0).mean())

            r_a_orc = np.nan
            if np.all(np.isfinite(av_s)) and np.std(av_s) > 1e-12:
                r_a_orc = float(sp_stats.spearmanr(av_s, a_orc_cd[sm])[0])

            row = {
                "dataset": dataset,
                "split": split_key,
                "seed": int(seed),
                "ref_tag": ref_tag,
                "panel": panel,
                "version": version,
                "loss_type": bundle["loss_type"],
                "regime_filter": regime_filter,
                "subset": sname,
                "method": mname,
                "category": cat,
                "is_oracle": is_orc,
                "n_groups": int(sm.sum()),
                "mse_target": mean_mse,
                "mse_all": float(np.mean(ma)),
                "r2_de50_raw": float(np.mean(vec_m["r2_de50_raw"][sm])) if vec_m is not None else np.nan,
                "r2_de50_clipped": float(np.mean(vec_m["r2_de50_clipped"][sm])) if vec_m is not None else np.nan,
                "pr_delta_de50": float(np.mean(vec_m["pr_delta_de50"][sm])) if vec_m is not None else np.nan,
                "sp_delta_de50": float(np.mean(vec_m["sp_delta_de50"][sm])) if vec_m is not None else np.nan,
                "sign_acc_de50": float(np.mean(vec_m["sign_acc_de50"][sm])) if vec_m is not None else np.nan,
                "alpha_mean": float(np.nanmean(av_s)) if np.isfinite(av_s).any() else np.nan,
                "alpha_std": float(np.nanstd(av_s)) if np.isfinite(av_s).any() else np.nan,
                "rel_mag_effective": float(np.nanmean(df_test.loc[sm, f"{ref_tag}_{panel}_rel_mag"].to_numpy() * av_s)) if np.isfinite(av_s).any() else np.nan,
                "excess_mse_vs_ref": float(mean_mse - np.mean(rr_s)),
                "neg_transfer_rate": float(np.mean(mg > rr_s)),
                "pos_align_overcorr_rate": pos_align_overcorr,
                "oracle_regret_cd": float(mean_mse - mean_orc_cd),
                "oracle_regret_ctx": float(mean_mse - mean_orc_ctx),
                "adaptive_gain_vs_const": adapt_gain,
                "adaptive_gain_ci_ct_lo": ci_ct_lo,
                "adaptive_gain_ci_ct_hi": ci_ct_hi,
                "adaptive_gain_ci_drug_lo": ci_dr_lo,
                "adaptive_gain_ci_drug_hi": ci_dr_hi,
                "drug_win_rate_vs_const": drug_win_vs_const,
                "oracle_gap_closed_cd": gap_closed_cd,
                "oracle_gap_closed_ctx": gap_closed_ctx,
                "spearman_alpha_vs_oracle": r_a_orc,
            }
            summary_rows.append(row)

    cal_info = {
        "val_tuned_const": bundle["val_tuned_const"],
        "val_tuned_expr_tau": bundle["val_tuned_expr_tau"],
        "n_cal_used": bundle["n_cal_used"],
        "gate_params": {k: cp.meta["params"] for k, cp in bundle["fitted_gates"].items()},
        "gate_l2": {k: cp.l2_reg for k, cp in bundle["fitted_gates"].items()},
    }
    return pd.DataFrame(summary_rows), per_group_out, pd.DataFrame(perm_rows), cal_info


@torch.no_grad()
def run_flow_postproc_and_sc_diagnostics(
    dataset: str,
    split_key: str,
    seed: int,
    device: torch.device,
    alpha_by_group: Optional[Dict[str, float]] = None,
    max_groups_sc: int = 800,
) -> pd.DataFrame:
    """Section 14 zero-retraining post-hoc Flow diagnostics + single-cell distribution metrics:
      - Anchor-Only (Original Gate vs Calibrated Gate)
      - Original Flow
      - Flow + Residual Centering
      - Flow + Exact-Mean Recalibration
      - Flow + Nonnegative Simplex Projection
    Also evaluates Version II Population-level vs Cell-level gating!
    """
    cfg = DATASET_PRESETS[dataset]
    h5_p, emb_p = resolve_data_paths(dataset)
    adata, _, _ = load_dataset_and_drugs(h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key)
    _, split_info = contract(adata, cfg, dataset, split_key, seed)
    ev = PerturbationEvaluator(adata, cfg=cfg, split_key=split_key, device=str(device))

    ckpt_p = RESULTS / "celldrift" / f"celldrift_{dataset}_{split_key}_s{seed}.pt"
    model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
    verify(split_info, extra["split_info"])
    model = model.to(device).eval()
    d2i = extra["drug_to_idx"]

    energy_fn = SamplesLoss(loss="energy", backend="tensorized").to(device)
    sinkhorn_fn = SamplesLoss(loss="sinkhorn", blur=0.05, backend="tensorized").to(device)

    data = ev.eval_groups["ood"]
    ctrl_pools = data["ctrl_pools"]
    groups = data["groups"]
    # For tahoe_rep, filter to P14 for direct comparability; sample stratified if huge
    obs = adata.obs
    if dataset == "tahoe_rep" and "plate_num" in obs.columns:
        p14_cts = set(obs.loc[obs["plate_num"] == 14, cfg.celltype_key].astype(str).unique())
        groups = [g for g in groups if g["cell_type"] in p14_cts]

    rng = np.random.default_rng(seed + 42)
    if len(groups) > max_groups_sc:
        # Stratified subsample across cell types so every cell line & organ is evenly represented
        by_ct: Dict[str, List[Dict]] = {}
        for g in groups:
            by_ct.setdefault(g["cell_type"], []).append(g)
        per_ct = max(4, max_groups_sc // max(len(by_ct), 1))
        sel = []
        for ct in sorted(by_ct.keys()):
            gs = by_ct[ct]
            idx = rng.choice(len(gs), size=min(per_ct, len(gs)), replace=False)
            sel.extend(gs[i] for i in idx)
        groups = sel

    gpu_pools = {}
    for ct in sorted({g["cell_type"] for g in groups}):
        cp = ctrl_pools[ct]
        Xc = torch.from_numpy(cp["X"]).to(device)
        FMc = torch.from_numpy(cp["FM"]).to(device)
        e0n = torch.nn.functional.normalize(FMc, p=2, dim=-1)
        d_cos = (1.0 - (e0n @ model.train_centroids.T).max(dim=-1, keepdim=True).values).clamp(min=0.0)
        a_cell_orig = torch.exp(-model.ood_tau * d_cos)
        gpu_pools[ct] = (Xc, FMc, a_cell_orig, float(a_cell_orig.mean().item()))

    variants = [
        ("anchor_orig_celllevel", False, "none", "orig_cell"),
        ("anchor_orig_poplevel", False, "none", "orig_pop"),
        ("flow_original", True, "none", "orig_cell"),
        ("flow_residual_center", True, "residual_center", "orig_cell"),
        ("flow_exact_mean_recal", True, "exact_mean_recal", "orig_cell"),
        ("flow_simplex_proj", True, "simplex_proj", "orig_cell"),
    ]
    if alpha_by_group is not None:
        variants.extend([
            ("anchor_calibrated_pop", False, "none", "calibrated"),
            ("flow_calibrated_exact_mean_recal", True, "exact_mean_recal", "calibrated"),
            ("flow_calibrated_simplex_proj", True, "simplex_proj", "calibrated"),
        ])

    rows = []
    for vname, use_flow, pp, a_mode in variants:
        mse_de_l, mse_all_l, en_l, sk_l, std_r_l, cov_f_l, mean_err_l = [], [], [], [], [], [], []
        for g in groups:
            ct = g["cell_type"]
            Xc, FMc, a_orig_cell, a_orig_pop = gpu_pools[ct]
            de = g["idx_de"]
            Xt = torch.from_numpy(g["X_true"]).to(device)
            yt_m = g["y_true_mean"]

            if a_mode == "orig_cell":
                a_arg = a_orig_cell
            elif a_mode == "orig_pop":
                a_arg = a_orig_pop
            else:
                a_arg = float(alpha_by_group.get(g["comb"], a_orig_pop))

            Yp = predict_internal_gated(
                model, Xc, FMc, drug_id=d2i[g["drug"]], dose=float(g["dose"]),
                alpha_cell=a_arg, use_flow=use_flow, steps=4, flow_postproc=pp,
            )
            yp_m = Yp.mean(dim=0).cpu().numpy()
            mse_de_l.append(float(np.mean((yp_m[de] - yt_m[de]) ** 2)))
            mse_all_l.append(float(np.mean((yp_m - yt_m) ** 2)))

            # Mean preservation discrepancy vs anchor
            if use_flow:
                Y_anc = predict_internal_gated(model, Xc, FMc, drug_id=d2i[g["drug"]], dose=float(g["dose"]), alpha_cell=a_arg, use_flow=False)
                mean_err_l.append(float((Yp.mean(dim=0) - Y_anc.mean(dim=0)).abs().max().item()))
            else:
                mean_err_l.append(0.0)

            # Single-cell geometry on DE50 (subsampled up to 256 cells for fast exact Energy/Sinkhorn)
            yp_sc = Yp[:256, de]
            xt_sc = Xt[:256, de]
            en_l.append(float(energy_fn(xt_sc, yp_sc).item()))
            sk_l.append(float(sinkhorn_fn(xt_sc, yp_sc).item()))

            # SC std ratio & Covariance Frobenius error on DE50
            st_t = xt_sc.std(dim=0).cpu().numpy()
            st_p = yp_sc.std(dim=0).cpu().numpy()
            act = st_t > 1e-2
            if act.any():
                std_r_l.append(float(np.median(st_p[act] / st_t[act])))
            if len(xt_sc) >= 5 and len(yp_sc) >= 5:
                ct_mat = torch.cov(xt_sc.T).cpu().numpy()
                cp_mat = torch.cov(yp_sc.T).cpu().numpy()
                cov_f_l.append(float(np.linalg.norm(cp_mat - ct_mat, ord="fro")))

        rows.append({
            "dataset": dataset,
            "split": split_key,
            "seed": seed,
            "variant": vname,
            "n_groups_eval": len(groups),
            "mse_de50": float(np.mean(mse_de_l)),
            "mse_all": float(np.mean(mse_all_l)),
            "energy_de50": float(np.mean(en_l)),
            "sinkhorn_de50": float(np.mean(sk_l)),
            "sc_std_ratio_med": float(np.median(std_r_l)) if std_r_l else np.nan,
            "cov_frob_de50": float(np.mean(cov_f_l)) if cov_f_l else np.nan,
            "max_mean_drift_vs_anchor": float(np.mean(mean_err_l)),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--ooc-cal-dir", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--ref-tag", default="refB", choices=["refA", "refB"])
    ap.add_argument("--panel", default="de50", choices=["de50", "top500", "all"])
    ap.add_argument("--version", default="output_space", choices=["output_space", "internal"])
    ap.add_argument("--loss-type", default="direct_risk")
    ap.add_argument("--regime-filter", default="all")
    ap.add_argument("--filter-p14", action="store_true")
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()
    torch.set_num_threads(2)

    tdir = Path(args.test_cache)
    cdir = Path(args.ooc_cal_dir)
    df_test = pd.read_parquet(tdir / "features.parquet")
    if args.filter_p14 and "plate_num" in df_test.columns:
        df_test = df_test[df_test["plate_num"] == 14].reset_index(drop=True)
    df_cal = pd.read_parquet(cdir / "calibration_data.parquet")

    vec_npz = dict(np.load(tdir / "vectors.npz")) if (tdir / "vectors.npz").exists() else None
    t_film = dict(np.load(tdir / "internal_film_grid.npz")) if (tdir / "internal_film_grid.npz").exists() else None
    if t_film is not None and args.filter_p14:
        # Align film grid rows with filtered group_idx
        gi = df_test["group_idx"].to_numpy(dtype=int)
        t_film = {k: (v[gi] if k != "grid_alphas" else v) for k, v in t_film.items()}
    c_film = dict(np.load(cdir / "internal_film_grid.npz")) if (cdir / "internal_film_grid.npz").exists() else None

    df_sum, df_pg, df_perm, cal_info = evaluate_suite_on_split(
        args.dataset, args.split, args.seed, df_test, df_cal,
        vec_npz=vec_npz, test_film_npz=t_film, cal_film_npz=c_film,
        ref_tag=args.ref_tag, panel=args.panel, version=args.version,
        loss_type=args.loss_type, regime_filter=args.regime_filter, n_perm=args.n_perm,
    )
    out_p = Path(args.out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(f"{out_p}_summary.csv", index=False)
    df_pg.to_parquet(f"{out_p}_per_group.parquet", index=False)
    df_perm.to_csv(f"{out_p}_permutations.csv", index=False)
    with open(f"{out_p}_cal_info.json", "w") as f:
        json.dump(cal_info, f, indent=2)

    print(f"\n=== Evaluation Summary [{args.dataset}:{args.split} s{args.seed} | {args.version} | {args.ref_tag} | {args.panel}] ===")
    cols = ["subset", "method", "mse_target", "mse_all", "alpha_mean", "neg_transfer_rate", "adaptive_gain_vs_const", "oracle_gap_closed_cd", "oracle_regret_cd"]
    print(df_sum[df_sum["subset"] == "all"][cols].round(5).to_string(index=False))
    if "unseen" in set(df_sum["subset"]):
        print("\n--- Unseen Organ Subset ---")
        print(df_sum[df_sum["subset"] == "unseen"][cols].round(5).to_string(index=False))
    if len(df_perm) > 0:
        print("\n--- 4-Type Permutation Tests ---")
        print(df_perm[["method", "perm_p_global", "perm_p_within_seen", "perm_p_within_unseen", "perm_p_within_drug"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
