#!/usr/bin/env python3
"""Exp 6.1 (Vector Geometry & Error Decomposition) & Exp 6.3 (Universal Post-Hoc Manifold Gating).

Reads verified cached predictions & distances from `outputs/section6_extrapolation/cache/`
and computes:
  1. Exact per-group & per-cell-line correction geometry:
       - Alignment A = cos(r_hat, r*)
       - Relative magnitude M = ||r_hat|| / ||r*||
       - Over-correction margin V = M - 2A and rate I[M > 2A]
       - Diagnostic Oracle shrinkage alpha* (group-level and pooled cell-line level)
       - Excess MSE over Additive Delta_E = E_model - E_add (asserted exact to 1e-5!)
       - Potential adaptive shrinkage gain G_shrink = E(1) - E(alpha*)
  2. Multi-panel & multi-reference robustness:
       - 3 gene panels: DE50, strictly train-fixed Train-Top500, All-5000 HVGs
       - 2 shared references: Exact-Add (unclipped mean shift, primary) & Clipped-Add (benchmark Naive)
       - 2 prediction views: Raw end-to-end & Control-Drift-Removed (re-anchored at model's DMSO pred)
       - PertLift internal decomposition (shared_head vs ungated/gated context head)
  3. Rigorous non-parametric statistical suite (zero drug pseudo-replication):
       - Cell-line Spearman rho & Kendall tau vs BOTH d_scGPT and representation-free d_expr
       - 10,000-permutation exact p-values + 2,000-bootstrap 95% CIs
       - Seen-vs-Unseen Mann-Whitney U + Cliff's delta
       - Within-drug fixed-effect slope test across drugs
       - Sampling-noise confounder check & P6<->P14 noise-free cross-plate inner product check
  4. Exp 6.3: Universal zero-retraining post-hoc manifold gating on ALL baselines
     (No Gate vs Fixed Grid vs Shuffled x 1000 vs scGPT Gate vs Expr-PCA Gate vs Oracle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats

ROOT = Path(__file__).resolve().parents[2]
MODEL_DISPLAY = {
    "celldrift": "PertLift (Full)",
    "celldrift_anchor": "PertLift (Anchor)",
    "celldrift_ungated": "PertLift (Ungated, tau=0)",
    "celldrift_ungated_anchor": "PertLift (Ungated Anchor)",
    "celldrift_shared": "PertLift (Shared Only)",
    "scgen": "scGen",
    "cellot": "CellOT",
    "cellflow": "CellFlow",
    "crisp": "CRISP",
    "chemcpa": "chemCPA",
    "prnet": "PRnet",
    "squidiff": "Squidiff",
}


def perm_spearman(x: np.ndarray, y: np.ndarray, n_perm: int = 10000, seed: int = 42) -> Dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n": n, "spearman_r": np.nan, "perm_p": np.nan, "kendall_tau": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    obs = float(np.dot(rx, ry) / denom)
    tau = float(stats.kendalltau(x, y)[0])

    rng = np.random.default_rng(seed)
    # Vectorized exact permutation test in chunks of 2000
    exceed = 0
    for st in range(0, n_perm, 2000):
        b = min(2000, n_perm - st)
        idx = np.argsort(rng.random((b, n)), axis=1)
        ry_p = ry[idx]
        rs = (ry_p @ rx) / denom
        exceed += int(np.sum(np.abs(rs) >= abs(obs) - 1e-12))
    perm_p = float((exceed + 1) / (n_perm + 1))

    # Vectorized cell-line bootstrap 95% CI (exact tie-aware rankdata across axis=1, ~50x faster)
    B_boot = 2000
    b_idx = rng.integers(0, n, size=(B_boot, n))
    xb = x[b_idx]
    yb = y[b_idx]
    rxb = stats.rankdata(xb, axis=1)
    ryb = stats.rankdata(yb, axis=1)
    rxb -= rxb.mean(axis=1, keepdims=True)
    ryb -= ryb.mean(axis=1, keepdims=True)
    num = np.sum(rxb * ryb, axis=1)
    den = np.sqrt(np.sum(rxb * rxb, axis=1) * np.sum(ryb * ryb, axis=1))
    valid_b = den > 1e-12
    boot = num[valid_b] / den[valid_b]
    ci_lo, ci_hi = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))) if len(boot) else (np.nan, np.nan)
    return {"n": n, "spearman_r": obs, "perm_p": perm_p, "kendall_tau": tau, "ci_lo": ci_lo, "ci_hi": ci_hi}


def cliffs_delta_mwu(x_unseen: np.ndarray, x_seen: np.ndarray) -> Tuple[float, float]:
    xu = x_unseen[np.isfinite(x_unseen)]
    xs = x_seen[np.isfinite(x_seen)]
    if len(xu) < 2 or len(xs) < 2:
        return np.nan, np.nan
    u_stat, p_val = stats.mannwhitneyu(xu, xs, alternative="two-sided")
    # Cliff's delta = 2U / (n1 n2) - 1 (positive => unseen > seen)
    delta = float(2.0 * u_stat / (len(xu) * len(xs)) - 1.0)
    return delta, float(p_val)


def load_cohort_bundle(
    cache_root: Path,
    targets: List[Tuple[str, str, str]],  # (dataset, split, eval_split)
    seed: int,
    plate_filter: Optional[int],
    models: List[str],
) -> Dict:
    """Load and concatenate one or more (dataset, split, eval_split) caches into a unified bundle."""
    grp_dfs = []
    dist_dfs = []
    truth_chunks = {k: [] for k in ("mu_ctrl", "mu_true", "delta_add_exact", "delta_add_clip", "idx_de50")}
    pred_chunks: Dict[str, List[np.ndarray]] = {m: [] for m in models}
    ctrl_drift_chunks: Dict[str, List[Optional[np.ndarray]]] = {m: [] for m in models}
    celldrift_internal = {"delta_shared": [], "delta_ctx_raw": [], "delta_ctx_gated": []}
    top500_by_chunk = []
    p6_truth = None

    avail_models = list(models)
    for ds, sp_key, eval_sp in targets:
        cdir = cache_root / f"{ds}_{sp_key}_s{seed}"
        if not cdir.exists():
            raise FileNotFoundError(f"Cache directory missing: {cdir}")
        df_g = pd.read_csv(cdir / f"groups_{eval_sp}.csv")
        df_d = pd.read_csv(cdir / "distances.csv")
        df_d = df_d[df_d["eval_split"] == eval_sp].copy()
        tr = np.load(cdir / f"truth_{eval_sp}.npz")

        if plate_filter is not None and "plate_num" in df_g.columns:
            keep = (df_g["plate_num"].to_numpy() == plate_filter)
        else:
            keep = np.ones(len(df_g), dtype=bool)
        if not keep.any():
            continue

        df_g = df_g.loc[keep].reset_index(drop=True)
        df_g["source_tag"] = f"{ds}:{sp_key}:{eval_sp}"
        df_g["line_uid"] = df_g["source_tag"] + "::" + df_g["cell_type"].astype(str)
        df_d["source_tag"] = f"{ds}:{sp_key}:{eval_sp}"
        df_d["line_uid"] = df_d["source_tag"] + "::" + df_d["cell_type"].astype(str)
        df_d = df_d[df_d["line_uid"].isin(set(df_g["line_uid"]))].copy()

        grp_dfs.append(df_g)
        dist_dfs.append(df_d)
        for k in truth_chunks:
            truth_chunks[k].append(tr[k][keep])
        top500_by_chunk.append((len(df_g), tr["idx_train_top500"].astype(np.int32)))

        if (cdir / "p6_replicate_truth.npz").exists() and p6_truth is None:
            with np.load(cdir / "p6_replicate_truth.npz", allow_pickle=False) as p6_z:
                p6_keys = p6_z["keys"]
                p6_arr = p6_z["delta_p6"]
            p6_truth = {str(k): p6_arr[i] for i, k in enumerate(p6_keys)}

        mu_ctrl_chunk = tr["mu_ctrl"][keep]
        for m in list(avail_models):
            pp = cdir / f"pred_{eval_sp}_{m}.npz"
            if not pp.exists():
                avail_models.remove(m)
                pred_chunks.pop(m, None)
                ctrl_drift_chunks.pop(m, None)
                continue
            with np.load(pp, allow_pickle=False) as pz:
                pred_chunks[m].append(pz["mu_pred"][keep])
                if "mu_pred_ctrl" in pz and "ct_names" in pz:
                    mpc = pz["mu_pred_ctrl"]
                    ctn = pz["ct_names"]
                    ct_to_ctrl = {str(ct): mpc[i] for i, ct in enumerate(ctn)}
                    drift = np.stack([ct_to_ctrl[str(ct)] for ct in df_g["cell_type"].values], axis=0) - mu_ctrl_chunk
                    ctrl_drift_chunks[m].append(drift.astype(np.float32))
                else:
                    ctrl_drift_chunks[m].append(None)

                if m == "celldrift" and "delta_shared" in pz:
                    celldrift_internal["delta_shared"].append(pz["delta_shared"][keep])
                    celldrift_internal["delta_ctx_raw"].append(pz["delta_ctx_raw"][keep])
                    celldrift_internal["delta_ctx_gated"].append(pz["delta_ctx_gated"][keep])

    df_groups = pd.concat(grp_dfs, ignore_index=True)
    df_dists = pd.concat(dist_dfs, ignore_index=True)
    # Build per-group top500 index matrix (handles fold-specific train_top500 cleanly)
    idx_top500_per_grp = np.vstack([np.repeat(idx[None, :], n, axis=0) for n, idx in top500_by_chunk])

    bundle = {
        "groups": df_groups,
        "distances": df_dists,
        "mu_ctrl": np.concatenate(truth_chunks["mu_ctrl"], axis=0),
        "mu_true": np.concatenate(truth_chunks["mu_true"], axis=0),
        "delta_add_exact": np.concatenate(truth_chunks["delta_add_exact"], axis=0),
        "delta_add_clip": np.concatenate(truth_chunks["delta_add_clip"], axis=0),
        "idx_de50": np.concatenate(truth_chunks["idx_de50"], axis=0),
        "idx_top500": idx_top500_per_grp,
        "models": avail_models,
        "mu_pred": {m: np.concatenate(pred_chunks[m], axis=0) for m in avail_models},
        "ctrl_drift": {
            m: (np.concatenate(ctrl_drift_chunks[m], axis=0) if all(x is not None for x in ctrl_drift_chunks[m]) else None)
            for m in avail_models
        },
        "celldrift_internal": {
            k: (np.concatenate(v, axis=0) if len(v) == len(grp_dfs) else None)
            for k, v in celldrift_internal.items()
        },
        "p6_truth": p6_truth,
    }
    return bundle


def extract_panel_arrays(arr: np.ndarray, panel: str, idx_de50: np.ndarray, idx_top500: np.ndarray) -> np.ndarray:
    """Slice [N_g, G] -> [N_g, K] for the requested gene panel."""
    if panel == "all5000":
        return arr
    rows = np.arange(arr.shape[0])[:, None]
    if panel == "de50":
        return arr[rows, idx_de50]
    if panel == "train_top500":
        return arr[rows, idx_top500]
    raise ValueError(panel)


def compute_geometry_metrics_vectorized(
    delta_true: np.ndarray,
    delta_model: np.ndarray,
    delta_add: np.ndarray,
    ctrl_drift: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Vectorized exact geometry decomposition on [N_g, K] float64 arrays."""
    dt = delta_true.astype(np.float64)
    dm = delta_model.astype(np.float64)
    da = delta_add.astype(np.float64)
    K = dt.shape[1]

    r_star = dt - da
    r_hat = dm - da

    norm_rs_sq = np.sum(r_star * r_star, axis=1)
    norm_rh_sq = np.sum(r_hat * r_hat, axis=1)
    dot_rh_rs = np.sum(r_hat * r_star, axis=1)
    norm_rs = np.sqrt(norm_rs_sq)
    norm_rh = np.sqrt(norm_rh_sq)

    e_model = np.mean((dm - dt) ** 2, axis=1)
    e_add = norm_rs_sq / K
    excess_e = e_model - e_add

    # Exact algebraic identity verification!
    id_err = np.max(np.abs(excess_e - (norm_rh_sq - 2.0 * dot_rh_rs) / K))
    assert id_err < 1e-5, f"Algebraic identity violated: max_err={id_err}"

    valid = (norm_rh > 1e-8) & (norm_rs > 1e-8)
    align = np.where(valid, dot_rh_rs / (norm_rh * norm_rs + 1e-12), 0.0)
    rel_mag = np.where(norm_rs > 1e-8, norm_rh / (norm_rs + 1e-12), 0.0)
    margin_v = rel_mag - 2.0 * align
    over_corr = (margin_v > 0.0).astype(np.float64)

    # Assert exact equivalence M > 2A <=> E_model > E_add on valid non-degenerate groups
    strict_valid = (norm_rh > 1e-5) & (norm_rs > 1e-5) & (np.abs(margin_v) > 1e-6)
    if strict_valid.any():
        equiv_rate = float(np.mean((margin_v[strict_valid] > 0) == (excess_e[strict_valid] > 0)))
        assert equiv_rate > 0.9999, f"M > 2A equivalence failed: rate={equiv_rate}"

    alpha_unc = np.where(norm_rh_sq > 1e-12, dot_rh_rs / (norm_rh_sq + 1e-12), 0.0)
    alpha_star = np.clip(alpha_unc, 0.0, 1.0)
    e_opt = np.mean((alpha_star[:, None] * r_hat - r_star) ** 2, axis=1)
    shrink_gain = np.maximum(e_model - e_opt, 0.0)

    out = {
        "e_model": e_model,
        "e_add": e_add,
        "excess_e": excess_e,
        "norm_r_star": norm_rs,
        "norm_r_hat": norm_rh,
        "norm_rh_sq": norm_rh_sq,
        "norm_rs_sq": norm_rs_sq,
        "dot_rh_rs": dot_rh_rs,
        "alignment": align,
        "rel_mag": rel_mag,
        "margin_v": margin_v,
        "over_corr": over_corr,
        "alpha_star_group": alpha_star,
        "e_opt_group": e_opt,
        "shrink_gain_group": shrink_gain,
    }
    if ctrl_drift is not None:
        cd = ctrl_drift.astype(np.float64)
        rp = r_hat - cd
        c_sq = np.sum(cd * cd, axis=1)
        p_sq = np.sum(rp * rp, axis=1)
        out["ctrl_drift_mse"] = c_sq / K
        out["pert_corr_mse"] = p_sq / K
        out["ctrl_drift_share"] = c_sq / (c_sq + p_sq + 1e-12)
    return out


def analyze_bundle(bundle: Dict, cohort_name: str, out_dir: Path, n_shuffles: int = 1000) -> Dict:
    df_g = bundle["groups"]
    df_d = bundle["distances"].set_index("line_uid")
    line_uids = df_g["line_uid"].values
    unique_lines = sorted(df_d.index.tolist())
    line_to_idx = {l: i for i, l in enumerate(unique_lines)}
    g_line_idx = np.array([line_to_idx[l] for l in line_uids], dtype=int)
    n_lines = len(unique_lines)

    # Precompute line-level distance arrays
    d_scgpt = df_d.loc[unique_lines, "d_scgpt_cell_mean"].to_numpy(dtype=np.float64)
    d_expr = df_d.loc[unique_lines, "d_expr_pca128_cos"].to_numpy(dtype=np.float64)
    alpha_scgpt = df_d.loc[unique_lines, "alpha_scgpt_tau25_mean"].to_numpy(dtype=np.float64)
    is_unseen = df_d.loc[unique_lines, "is_unseen_organ"].to_numpy(dtype=bool)
    organs = df_d.loc[unique_lines, "organ"].astype(str).to_numpy()
    cell_lines = df_d.loc[unique_lines, "cell_line"].astype(str).to_numpy()

    # Calibrate unsupervised Expr-PCA gate tau (mean-matched to alpha_scgpt, zero OOD label tuning!)
    lo, hi = 0.0, 200.0
    target_mean_a = float(alpha_scgpt.mean())
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.exp(-mid * d_expr).mean()) > target_mean_a:
            lo = mid
        else:
            hi = mid
    tau_expr_matched = 0.5 * (lo + hi)
    alpha_expr = np.exp(-tau_expr_matched * d_expr)

    delta_true_full = bundle["mu_true"] - bundle["mu_ctrl"]
    idx_de50 = bundle["idx_de50"]
    idx_top500 = bundle["idx_top500"]

    # Prepare P6 noise-free aligned delta if available (for tahoe_rep)
    p6_delta_full = None
    p6_valid_mask = None
    if bundle["p6_truth"] is not None:
        p6_map = bundle["p6_truth"]
        p6_delta_full = np.zeros_like(delta_true_full)
        p6_valid_mask = np.zeros(len(df_g), dtype=bool)
        for i, (cl, dr) in enumerate(zip(df_g["cell_line"].values, df_g["drug"].values)):
            k = f"{cl}||{dr}"
            if k in p6_map:
                p6_delta_full[i] = p6_map[k]
                p6_valid_mask[i] = True

    cellline_rows = []
    corr_rows = []
    exp63_rows = []
    within_drug_rows = []
    p6_cross_rows = []

    # Noise confounder check per panel
    noise_stats = {}
    for panel, col in [("de50", "noise_var_de50"), ("train_top500", "noise_var_top500"), ("all5000", "noise_var_all5000")]:
        line_noise = np.array([df_g.loc[g_line_idx == l, col].mean() for l in range(n_lines)])
        noise_stats[panel] = {
            "scgpt": perm_spearman(d_scgpt, line_noise, n_perm=5000, seed=101),
            "expr": perm_spearman(d_expr, line_noise, n_perm=5000, seed=102),
        }

    # Build list of (model_tag, pred_view, ref_type, panel) jobs
    # Primary matrix: ALL models x 3 panels x 2 refs x raw view + ctrl_reanchored on DE50/All5000/Top500 + PertLift internal
    panels = ["de50", "train_top500", "all5000"]
    refs = [("exact_add", bundle["delta_add_exact"]), ("clip_add", bundle["delta_add_clip"])]

    for ref_name, delta_add_full in refs:
        for panel in panels:
            dt_p = extract_panel_arrays(delta_true_full, panel, idx_de50, idx_top500)
            da_p = extract_panel_arrays(delta_add_full, panel, idx_de50, idx_top500)
            K = dt_p.shape[1]
            p6_p = extract_panel_arrays(p6_delta_full, panel, idx_de50, idx_top500) if p6_delta_full is not None else None

            for m_name in bundle["models"]:
                dm_raw_full = bundle["mu_pred"][m_name] - bundle["mu_ctrl"]
                cd_full = bundle["ctrl_drift"].get(m_name, None)

                views = [("raw", dm_raw_full, cd_full)]
                if cd_full is not None and m_name not in ("celldrift", "celldrift_anchor", "celldrift_ungated", "celldrift_ungated_anchor", "celldrift_shared"):
                    views.append(("ctrl_reanchored", dm_raw_full - cd_full, None))

                for view_name, dm_full, cd_arr in views:
                    dm_p = extract_panel_arrays(dm_full, panel, idx_de50, idx_top500)
                    cd_p = extract_panel_arrays(cd_arr, panel, idx_de50, idx_top500) if cd_arr is not None else None
                    g_res = compute_geometry_metrics_vectorized(dt_p, dm_p, da_p, ctrl_drift=cd_p)

                    # Cell-line aggregation
                    line_records = []
                    for l in range(n_lines):
                        msk = (g_line_idx == l)
                        n_gl = int(msk.sum())
                        dot_sum = float(g_res["dot_rh_rs"][msk].sum())
                        rh_sq_sum = float(g_res["norm_rh_sq"][msk].sum())
                        rs_sq_sum = float(g_res["norm_rs_sq"][msk].sum())
                        alpha_pooled = float(np.clip(dot_sum / (rh_sq_sum + 1e-12), 0.0, 1.0)) if rh_sq_sum > 1e-12 else 0.0
                        # Exact pooled MSE at alpha=1 vs alpha=alpha_pooled vs alpha=0
                        e_m_l = float(g_res["e_model"][msk].mean())
                        e_a_l = float(g_res["e_add"][msk].mean())
                        e_pool_opt = float((alpha_pooled ** 2 * rh_sq_sum - 2.0 * alpha_pooled * dot_sum + rs_sq_sum) / (n_gl * K))
                        pool_gain = max(e_m_l - e_pool_opt, 0.0)
                        align_pooled = float(dot_sum / (np.sqrt(rh_sq_sum * rs_sq_sum) + 1e-12))
                        rel_mag_pooled = float(np.sqrt(rh_sq_sum / (rs_sq_sum + 1e-12)))

                        rec = {
                            "cohort": cohort_name,
                            "model": m_name,
                            "model_label": MODEL_DISPLAY.get(m_name, m_name),
                            "view": view_name,
                            "ref_type": ref_name,
                            "panel": panel,
                            "line_uid": unique_lines[l],
                            "cell_line": cell_lines[l],
                            "organ": organs[l],
                            "is_unseen_organ": bool(is_unseen[l]),
                            "n_groups": n_gl,
                            "d_scgpt": d_scgpt[l],
                            "d_expr": d_expr[l],
                            "alpha_scgpt": alpha_scgpt[l],
                            "e_model": e_m_l,
                            "e_add": e_a_l,
                            "excess_e": e_m_l - e_a_l,
                            "beats_add": bool(e_m_l < e_a_l),
                            "alignment_mean": float(g_res["alignment"][msk].mean()),
                            "alignment_pooled": align_pooled,
                            "rel_mag_mean": float(g_res["rel_mag"][msk].mean()),
                            "rel_mag_med": float(np.median(g_res["rel_mag"][msk])),
                            "rel_mag_pooled": rel_mag_pooled,
                            "margin_v_mean": float(g_res["margin_v"][msk].mean()),
                            "over_corr_rate": float(g_res["over_corr"][msk].mean()),
                            "alpha_star_group_mean": float(g_res["alpha_star_group"][msk].mean()),
                            "alpha_star_pooled": alpha_pooled,
                            "shrink_gain_group": float(g_res["shrink_gain_group"][msk].mean()),
                            "shrink_gain_pooled": pool_gain,
                            "ctrl_drift_mse": float(g_res["ctrl_drift_mse"][msk].mean()) if "ctrl_drift_mse" in g_res else np.nan,
                            "pert_corr_mse": float(g_res["pert_corr_mse"][msk].mean()) if "pert_corr_mse" in g_res else np.nan,
                            "ctrl_drift_share": float(g_res["ctrl_drift_share"][msk].mean()) if "ctrl_drift_share" in g_res else np.nan,
                        }
                        line_records.append(rec)
                        cellline_rows.append(rec)

                    ldf = pd.DataFrame(line_records)

                    # Cell-line correlations against BOTH d_scgpt and d_expr
                    metrics_to_test = [
                        ("alignment_mean", "down"),
                        ("alignment_pooled", "down"),
                        ("rel_mag_mean", "flat_or_up"),
                        ("rel_mag_pooled", "flat_or_up"),
                        ("over_corr_rate", "up"),
                        ("alpha_star_pooled", "down"),
                        ("alpha_star_group_mean", "down"),
                        ("excess_e", "up"),
                        ("shrink_gain_pooled", "up"),
                    ]
                    for dist_col, dist_arr in [("d_scgpt", d_scgpt), ("d_expr", d_expr)]:
                        for m_col, exp_dir in metrics_to_test:
                            vals = ldf[m_col].to_numpy(dtype=np.float64)
                            st = perm_spearman(dist_arr, vals, n_perm=10000, seed=1327)
                            s_vals = vals[~is_unseen]
                            u_vals = vals[is_unseen]
                            cd_eff, mwu_p = cliffs_delta_mwu(u_vals, s_vals)
                            corr_rows.append(
                                {
                                    "cohort": cohort_name,
                                    "model": m_name,
                                    "model_label": MODEL_DISPLAY.get(m_name, m_name),
                                    "view": view_name,
                                    "ref_type": ref_name,
                                    "panel": panel,
                                    "dist_axis": dist_col,
                                    "metric": m_col,
                                    "expected_trend": exp_dir,
                                    "seen_mean": float(np.nanmean(s_vals)) if len(s_vals) else np.nan,
                                    "unseen_mean": float(np.nanmean(u_vals)) if len(u_vals) else np.nan,
                                    "all_mean": float(np.nanmean(vals)),
                                    "cliffs_delta_unseen_vs_seen": cd_eff,
                                    "mwu_p": mwu_p,
                                    **st,
                                }
                            )

                    # Within-drug fixed-effect slope test (on raw view, DE50 & All5000 & Train-Top500)
                    if view_name == "raw" and ref_name == "exact_add":
                        g_dist_scgpt = d_scgpt[g_line_idx]
                        g_dist_expr = d_expr[g_line_idx]
                        drugs_arr = df_g["drug"].values
                        for dist_name, g_d in [("d_scgpt", g_dist_scgpt), ("d_expr", g_dist_expr)]:
                            for m_key, m_vec in [
                                ("alignment", g_res["alignment"]),
                                ("rel_mag", g_res["rel_mag"]),
                                ("alpha_star_group", g_res["alpha_star_group"]),
                                ("excess_e", g_res["excess_e"]),
                                ("shrink_gain_group", g_res["shrink_gain_group"]),
                            ]:
                                rhos = []
                                for dr in np.unique(drugs_arr):
                                    dm_mask = drugs_arr == dr
                                    if dm_mask.sum() >= 8 and np.std(g_d[dm_mask]) > 1e-12 and np.std(m_vec[dm_mask]) > 1e-12:
                                        r_d = stats.spearmanr(g_d[dm_mask], m_vec[dm_mask])[0]
                                        if np.isfinite(r_d):
                                            rhos.append(float(r_d))
                                rhos = np.array(rhos)
                                if len(rhos) >= 5:
                                    rng_b = np.random.default_rng(1327)
                                    b_means = rhos[rng_b.integers(0, len(rhos), size=(2000, len(rhos)))].mean(axis=1)
                                    within_drug_rows.append(
                                        {
                                            "cohort": cohort_name,
                                            "model": m_name,
                                            "ref_type": ref_name,
                                            "panel": panel,
                                            "dist_axis": dist_name,
                                            "metric": m_key,
                                            "n_drugs": len(rhos),
                                            "mean_rho": float(rhos.mean()),
                                            "median_rho": float(np.median(rhos)),
                                            "frac_neg": float(np.mean(rhos < 0)),
                                            "frac_pos": float(np.mean(rhos > 0)),
                                            "ci_lo": float(np.quantile(b_means, 0.025)),
                                            "ci_hi": float(np.quantile(b_means, 0.975)),
                                            "wilcoxon_p": float(stats.wilcoxon(rhos)[1]),
                                        }
                                    )

                    # P6 <-> P14 noise-free cross-plate inner product check
                    if p6_p is not None and view_name == "raw" and ref_name == "exact_add" and panel in ("de50", "train_top500", "all5000"):
                        r_hat_p = dm_p.astype(np.float64) - da_p.astype(np.float64)
                        r_star_p6 = p6_p.astype(np.float64) - da_p.astype(np.float64)
                        cross_alpha = []
                        cross_align = []
                        for l in range(n_lines):
                            msk = (g_line_idx == l) & p6_valid_mask
                            if msk.sum() < 5:
                                cross_alpha.append(np.nan)
                                cross_align.append(np.nan)
                                continue
                            dot_c = float(np.sum(r_hat_p[msk] * r_star_p6[msk]))
                            rh2 = float(np.sum(r_hat_p[msk] ** 2))
                            rs2 = float(np.sum(r_star_p6[msk] ** 2))
                            cross_alpha.append(float(np.clip(dot_c / (rh2 + 1e-12), 0.0, 1.0)))
                            cross_align.append(float(dot_c / (np.sqrt(rh2 * rs2) + 1e-12)))
                        cross_alpha = np.array(cross_alpha)
                        cross_align = np.array(cross_align)
                        st_a = perm_spearman(d_scgpt, cross_align, n_perm=5000, seed=301)
                        st_al = perm_spearman(d_scgpt, cross_alpha, n_perm=5000, seed=302)
                        p6_cross_rows.append(
                            {
                                "cohort": cohort_name,
                                "model": m_name,
                                "panel": panel,
                                "seen_align_p6": float(np.nanmean(cross_align[~is_unseen])),
                                "unseen_align_p6": float(np.nanmean(cross_align[is_unseen])),
                                "rho_align_scgpt": st_a["spearman_r"],
                                "p_align_scgpt": st_a["perm_p"],
                                "seen_alpha_p6": float(np.nanmean(cross_alpha[~is_unseen])),
                                "unseen_alpha_p6": float(np.nanmean(cross_alpha[is_unseen])),
                                "rho_alpha_scgpt": st_al["spearman_r"],
                                "p_alpha_scgpt": st_al["perm_p"],
                            }
                        )

                    # ---- Exp 6.3: Universal Post-Hoc Manifold Gating on EVERY model ----
                    if view_name == "raw":
                        # Precompute per-line quadratic coefficients: E_l(g) = (g^2 * A_l - 2 g B_l + C_l) / (n_l * K)
                        n_l_arr = np.array([np.sum(g_line_idx == l) for l in range(n_lines)], dtype=np.float64)
                        A_l = np.array([g_res["norm_rh_sq"][g_line_idx == l].sum() for l in range(n_lines)], dtype=np.float64) / (n_l_arr * K)
                        B_l = np.array([g_res["dot_rh_rs"][g_line_idx == l].sum() for l in range(n_lines)], dtype=np.float64) / (n_l_arr * K)
                        C_l = np.array([g_res["norm_rs_sq"][g_line_idx == l].sum() for l in range(n_lines)], dtype=np.float64) / (n_l_arr * K)
                        w_all = n_l_arr / n_l_arr.sum()
                        w_seen = np.where(~is_unseen, n_l_arr, 0.0)
                        w_unseen = np.where(is_unseen, n_l_arr, 0.0)
                        if w_seen.sum() > 0:
                            w_seen /= w_seen.sum()
                        if w_unseen.sum() > 0:
                            w_unseen /= w_unseen.sum()

                        def eval_g(g_vec: np.ndarray) -> Tuple[float, float, float, int, int]:
                            e_l = g_vec ** 2 * A_l - 2.0 * g_vec * B_l + C_l
                            all_e = float(np.sum(w_all * e_l))
                            s_e = float(np.sum(w_seen * e_l)) if (~is_unseen).any() else np.nan
                            u_e = float(np.sum(w_unseen * e_l)) if is_unseen.any() else np.nan
                            s_wins = int(np.sum((e_l < C_l)[~is_unseen]))
                            u_wins = int(np.sum((e_l < C_l)[is_unseen]))
                            return all_e, s_e, u_e, s_wins, u_wins

                        # Fixed grid to find exact best fixed constant (overall & unseen)
                        grid_g = np.linspace(0.0, 1.0, 101)
                        grid_all = [eval_g(np.full(n_lines, g0))[0] for g0 in grid_g]
                        grid_u = [eval_g(np.full(n_lines, g0))[2] for g0 in grid_g]
                        best_g_all = float(grid_g[int(np.argmin(grid_all))])
                        best_g_u = float(grid_g[int(np.argmin(grid_u))]) if is_unseen.any() else best_g_all
                        oracle_g = np.clip(B_l / (A_l + 1e-12), 0.0, 1.0)

                        # Shuffled gate null (B = n_shuffles permutations of alpha_scgpt)
                        rng_s = np.random.default_rng(1327)
                        shuf_all = np.empty(n_shuffles)
                        shuf_u = np.empty(n_shuffles)
                        for si in range(n_shuffles):
                            p_a = rng_s.permutation(alpha_scgpt)
                            ea, _, eu, _, _ = eval_g(p_a)
                            shuf_all[si] = ea
                            shuf_u[si] = eu

                        real_all, real_s, real_u, real_sw, real_uw = eval_g(alpha_scgpt)
                        p_shuf_all = float((np.sum(shuf_all <= real_all) + 1) / (n_shuffles + 1))
                        p_shuf_u = float((np.sum(shuf_u <= real_u) + 1) / (n_shuffles + 1)) if is_unseen.any() else np.nan

                        # Also sweep tau in {10, 15, 25, 40} for scGPT post-hoc gating
                        posthoc_strats = [
                            ("ungated_g1.0", np.ones(n_lines)),
                            ("additive_g0.0", np.zeros(n_lines)),
                            ("fixed_mean_matched", np.full(n_lines, target_mean_a)),
                            ("fixed_best_all", np.full(n_lines, best_g_all)),
                            ("fixed_best_unseen", np.full(n_lines, best_g_u)),
                            ("real_scgpt_tau25", alpha_scgpt),
                            ("real_scgpt_tau15", np.exp(-15.0 * d_scgpt)),
                            ("real_scgpt_tau40", np.exp(-40.0 * d_scgpt)),
                            ("real_expr_pca_matched", alpha_expr),
                            ("oracle_per_line", oracle_g),
                        ]
                        for st_name, g_v in posthoc_strats:
                            ea, es, eu, sw, uw = eval_g(g_v)
                            exp63_rows.append(
                                {
                                    "cohort": cohort_name,
                                    "model": m_name,
                                    "model_label": MODEL_DISPLAY.get(m_name, m_name),
                                    "ref_type": ref_name,
                                    "panel": panel,
                                    "strategy": st_name,
                                    "mean_g": float(g_v.mean()),
                                    "all_mse": ea,
                                    "seen_mse": es,
                                    "unseen_mse": eu,
                                    "seen_wins_vs_add": sw,
                                    "seen_total": int(np.sum(~is_unseen)),
                                    "unseen_wins_vs_add": uw,
                                    "unseen_total": int(np.sum(is_unseen)),
                                    "perm_p_vs_shuf_all": p_shuf_all if st_name == "real_scgpt_tau25" else np.nan,
                                    "perm_p_vs_shuf_unseen": p_shuf_u if st_name == "real_scgpt_tau25" else np.nan,
                                }
                            )
                        exp63_rows.append(
                            {
                                "cohort": cohort_name,
                                "model": m_name,
                                "model_label": MODEL_DISPLAY.get(m_name, m_name),
                                "ref_type": ref_name,
                                "panel": panel,
                                "strategy": f"shuffled_null_B{n_shuffles}",
                                "mean_g": target_mean_a,
                                "all_mse": float(shuf_all.mean()),
                                "seen_mse": np.nan,
                                "unseen_mse": float(np.nanmean(shuf_u)),
                                "seen_wins_vs_add": -1,
                                "seen_total": int(np.sum(~is_unseen)),
                                "unseen_wins_vs_add": -1,
                                "unseen_total": int(np.sum(is_unseen)),
                                "perm_p_vs_shuf_all": np.nan,
                                "perm_p_vs_shuf_unseen": np.nan,
                            }
                        )

    # ---- PertLift Internal Decomposition (shared_head vs ungated/gated context head) ----
    internal_rows = []
    if bundle["celldrift_internal"]["delta_shared"] is not None:
        d_sh_full = bundle["celldrift_internal"]["delta_shared"]
        d_raw_full = bundle["celldrift_internal"]["delta_ctx_raw"]
        d_gt_full = bundle["celldrift_internal"]["delta_ctx_gated"]
        for panel in panels:
            dt_p = extract_panel_arrays(delta_true_full, panel, idx_de50, idx_top500)
            sh_p = extract_panel_arrays(d_sh_full, panel, idx_de50, idx_top500)
            for tag, ctx_full in [("pertlift_internal_ungated", d_raw_full), ("pertlift_internal_gated", d_gt_full)]:
                ctx_p = extract_panel_arrays(ctx_full, panel, idx_de50, idx_top500)
                g_res = compute_geometry_metrics_vectorized(dt_p, sh_p + ctx_p, sh_p)
                K = dt_p.shape[1]
                for l in range(n_lines):
                    msk = (g_line_idx == l)
                    n_gl = int(msk.sum())
                    dot_s = float(g_res["dot_rh_rs"][msk].sum())
                    rh2 = float(g_res["norm_rh_sq"][msk].sum())
                    rs2 = float(g_res["norm_rs_sq"][msk].sum())
                    internal_rows.append(
                        {
                            "cohort": cohort_name,
                            "branch": tag,
                            "panel": panel,
                            "line_uid": unique_lines[l],
                            "cell_line": cell_lines[l],
                            "organ": organs[l],
                            "is_unseen_organ": bool(is_unseen[l]),
                            "d_scgpt": d_scgpt[l],
                            "d_expr": d_expr[l],
                            "alpha_scgpt": alpha_scgpt[l],
                            "alignment_mean": float(g_res["alignment"][msk].mean()),
                            "alignment_pooled": float(dot_s / (np.sqrt(rh2 * rs2) + 1e-12)),
                            "rel_mag_pooled": float(np.sqrt(rh2 / (rs2 + 1e-12))),
                            "alpha_star_pooled": float(np.clip(dot_s / (rh2 + 1e-12), 0.0, 1.0)),
                            "excess_e_vs_shared": float(g_res["excess_e"][msk].mean()),
                            "over_corr_rate": float(g_res["over_corr"][msk].mean()),
                        }
                    )

    df_cl = pd.DataFrame(cellline_rows)
    df_corr = pd.DataFrame(corr_rows)
    df_63 = pd.DataFrame(exp63_rows)
    df_wd = pd.DataFrame(within_drug_rows)
    df_p6 = pd.DataFrame(p6_cross_rows)
    df_int = pd.DataFrame(internal_rows)

    df_cl.to_csv(out_dir / f"exp61_cellline_{cohort_name}.csv", index=False)
    df_corr.to_csv(out_dir / f"exp61_correlations_{cohort_name}.csv", index=False)
    df_63.to_csv(out_dir / f"exp63_posthoc_gating_{cohort_name}.csv", index=False)
    if not df_wd.empty:
        df_wd.to_csv(out_dir / f"exp61_within_drug_{cohort_name}.csv", index=False)
    if not df_p6.empty:
        df_p6.to_csv(out_dir / f"exp61_p6_noisefree_{cohort_name}.csv", index=False)
    if not df_int.empty:
        df_int.to_csv(out_dir / f"exp61_pertlift_internal_{cohort_name}.csv", index=False)

    return {
        "cohort": cohort_name,
        "n_lines": n_lines,
        "n_seen": int(np.sum(~is_unseen)),
        "n_unseen": int(np.sum(is_unseen)),
        "n_groups": len(df_g),
        "tau_expr_matched": tau_expr_matched,
        "noise_stats": noise_stats,
        "df_cl": df_cl,
        "df_corr": df_corr,
        "df_63": df_63,
        "df_wd": df_wd,
        "df_p6": df_p6,
        "df_int": df_int,
    }


def write_markdown_report(results_list: List[Dict], abl_dir: Path, out_path: Path) -> None:
    md = ["# Section 6 Decisive Experiment Report: When Does Context Conditioning Hurt?\n"]
    for res in results_list:
        cname = res["cohort"]
        md.append(f"## Cohort: `{cname}` ({res['n_lines']} cell lines: {res['n_seen']} seen, {res['n_unseen']} unseen | {res['n_groups']} groups)\n")

        # Noise confounder check
        md.append("### Sampling-Noise Confounder Check (Distance vs Empirical Noise Variance)\n")
        for panel, ns in res["noise_stats"].items():
            md.append(
                f"- `{panel}`: vs `d_scGPT` rho={ns['scgpt']['spearman_r']:+.3f} (p={ns['scgpt']['perm_p']:.4f}) | "
                f"vs `d_expr` rho={ns['expr']['spearman_r']:+.3f} (p={ns['expr']['perm_p']:.4f})"
            )
        md.append("")

        # Main Exp 6.1 summary table (DE50, Exact-Add AND Clipped-Add, raw view)
        df_cl = res["df_cl"]
        df_corr = res["df_corr"]
        for ref_t in ("exact_add", "clip_add"):
            for panel in ("de50", "train_top500", "all5000"):
                sub_cl = df_cl[(df_cl["ref_type"] == ref_t) & (df_cl["panel"] == panel) & (df_cl["view"] == "raw")]
                sub_c = df_corr[(df_corr["ref_type"] == ref_t) & (df_corr["panel"] == panel) & (df_corr["view"] == "raw") & (df_corr["dist_axis"] == "d_scgpt")]
                if sub_cl.empty:
                    continue
                md.append(f"### Exp 6.1 — `{panel}` | ref=`{ref_t}` (Raw End-to-End)\n")
                md.append("| Model | Seen→Unseen Wins | Align A (Seen→Unseen) | RelMag M (Seen→Unseen) | OverCorr I[M>2A] | Oracle α* (Seen→Unseen) | Excess MSE ΔE (Seen→Unseen) | ρ(d_scGPT, A) [p] | ρ(d_scGPT, α*) [p] | ρ(d_scGPT, ΔE) [p] |")
                md.append("| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |")
                for m in sub_cl["model"].unique():
                    sm = sub_cl[sub_cl["model"] == m]
                    s_df = sm[~sm["is_unseen_organ"]]
                    u_df = sm[sm["is_unseen_organ"]]
                    sw = int(s_df["beats_add"].sum()) if len(s_df) else 0
                    uw = int(u_df["beats_add"].sum()) if len(u_df) else 0
                    lbl = sm["model_label"].iloc[0]

                    def fmt_pair(col, fmt=".3f"):
                        sv = s_df[col].mean() if len(s_df) else np.nan
                        uv = u_df[col].mean() if len(u_df) else np.nan
                        return f"{sv:{fmt}}→{uv:{fmt}}" if np.isfinite(sv) and np.isfinite(uv) else f"{sm[col].mean():{fmt}}"

                    def get_rho(mcol):
                        r = sub_c[(sub_c["model"] == m) & (sub_c["metric"] == mcol)]
                        if r.empty:
                            return "—"
                        return f"{r['spearman_r'].iloc[0]:+.3f} ({r['perm_p'].iloc[0]:.4f})"

                    wins_str = f"{sw}/{len(s_df)} → {uw}/{len(u_df)}" if len(s_df) else f"{uw}/{len(u_df)}"
                    md.append(
                        f"| {lbl} | {wins_str} | {fmt_pair('alignment_pooled')} | {fmt_pair('rel_mag_pooled')} | "
                        f"{fmt_pair('over_corr_rate', '.1%')} | {fmt_pair('alpha_star_pooled')} | {fmt_pair('excess_e', '+.4f')} | "
                        f"{get_rho('alignment_pooled')} | {get_rho('alpha_star_pooled')} | {get_rho('excess_e')} |"
                    )
                md.append("")

        # Control-drift decomposition on DE50 Exact-Add
        sub_cd = df_cl[(df_cl["ref_type"] == "exact_add") & (df_cl["panel"] == "de50") & (df_cl["view"] == "ctrl_reanchored")]
        if not sub_cd.empty:
            md.append("### Control-Drift-Removed Verification (`de50`, `exact_add`, Control Re-Anchored)\n")
            md.append("| Model | Drift Share (Seen→Unseen) | Re-Anchored Align A | Re-Anchored α* | Re-Anchored ΔE | ρ(d_scGPT, A_pert) | ρ(d_scGPT, α*_pert) |")
            md.append("| --- | --- | --- | --- | --- | ---: | ---: |")
            for m in sub_cd["model"].unique():
                sm_ra = sub_cd[sub_cd["model"] == m]
                sm_raw = df_cl[(df_cl["ref_type"] == "exact_add") & (df_cl["panel"] == "de50") & (df_cl["view"] == "raw") & (df_cl["model"] == m)]
                sc_ra = df_corr[(df_corr["ref_type"] == "exact_add") & (df_corr["panel"] == "de50") & (df_corr["view"] == "ctrl_reanchored") & (df_corr["dist_axis"] == "d_scgpt") & (df_corr["model"] == m)]

                def fp(df_, col, fmt=".3f"):
                    s_ = df_[~df_["is_unseen_organ"]][col].mean()
                    u_ = df_[df_["is_unseen_organ"]][col].mean()
                    return f"{s_:{fmt}}→{u_:{fmt}}" if np.isfinite(s_) and np.isfinite(u_) else f"{df_[col].mean():{fmt}}"

                r_a = sc_ra[sc_ra["metric"] == "alignment_pooled"]
                r_al = sc_ra[sc_ra["metric"] == "alpha_star_pooled"]
                md.append(
                    f"| {sm_ra['model_label'].iloc[0]} | {fp(sm_raw, 'ctrl_drift_share', '.1%')} | "
                    f"{fp(sm_ra, 'alignment_pooled')} | {fp(sm_ra, 'alpha_star_pooled')} | {fp(sm_ra, 'excess_e', '+.4f')} | "
                    f"{r_a['spearman_r'].iloc[0]:+.3f} ({r_a['perm_p'].iloc[0]:.4f}) | "
                    f"{r_al['spearman_r'].iloc[0]:+.3f} ({r_al['perm_p'].iloc[0]:.4f}) |"
                )
            md.append("")

        # Exp 6.3 Universal Post-Hoc Gating Summary (DE50, exact_add)
        df_63 = res["df_63"]
        sub63 = df_63[(df_63["ref_type"] == "exact_add") & (df_63["panel"] == "de50")]
        if not sub63.empty:
            md.append("### Exp 6.3 — Universal Post-Hoc Manifold Gating (`de50`, `exact_add`)\n")
            md.append("| Model | Ungated MSE (S / U) | Fixed-Matched (S / U) | Shuffled Null (All / U) | scGPT Gate τ=25 (S / U) | Expr-PCA Gate (S / U) | Oracle α* (S / U) | Unseen Wins (Raw→Gated) | Perm p (All / U) |")
            md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for m in sub63["model"].unique():
                sm = sub63[sub63["model"] == m].set_index("strategy")
                lbl = sm["model_label"].iloc[0]

                def p2(st, c1="seen_mse", c2="unseen_mse"):
                    if st not in sm.index:
                        return "—"
                    v1, v2 = sm.loc[st, c1], sm.loc[st, c2]
                    if np.isfinite(v1) and np.isfinite(v2):
                        return f"{v1:.4f} / {v2:.4f}"
                    return f"{sm.loc[st, 'all_mse']:.4f}"

                sh_st = [k for k in sm.index if k.startswith("shuffled_null_")][0]
                sh_str = f"{sm.loc[sh_st, 'all_mse']:.4f} / {sm.loc[sh_st, 'unseen_mse']:.4f}" if np.isfinite(sm.loc[sh_st, "unseen_mse"]) else f"{sm.loc[sh_st, 'all_mse']:.4f}"
                u_raw = f"{int(sm.loc['ungated_g1.0', 'unseen_wins_vs_add'])}/{int(sm.loc['ungated_g1.0', 'unseen_total'])}"
                u_gt = f"{int(sm.loc['real_scgpt_tau25', 'unseen_wins_vs_add'])}/{int(sm.loc['real_scgpt_tau25', 'unseen_total'])}"
                pa = sm.loc["real_scgpt_tau25", "perm_p_vs_shuf_all"]
                pu = sm.loc["real_scgpt_tau25", "perm_p_vs_shuf_unseen"]
                p_str = f"{pa:.4f} / {pu:.4f}" if np.isfinite(pu) else f"{pa:.4f}"
                md.append(
                    f"| {lbl} | {p2('ungated_g1.0')} | {p2('fixed_mean_matched')} | {sh_str} | "
                    f"{p2('real_scgpt_tau25')} | {p2('real_expr_pca_matched')} | {p2('oracle_per_line')} | "
                    f"{u_raw} → {u_gt} | {p_str} |"
                )
            md.append("")

    # Append Exp 6.2 & Exp 6.4 tables if available
    if abl_dir.exists():
        for csv_p in sorted(abl_dir.glob("exp62_gate_necessity_*.csv")):
            df62 = pd.read_csv(csv_p)
            md.append(f"## Exp 6.2 — PertLift Gate Necessity (`{csv_p.stem}`)\n")
            for mode in df62["mode"].unique():
                sub = df62[df62["mode"] == mode]
                g = sub.groupby("strategy", sort=False).mean(numeric_only=True)
                md.append(f"### Mode: `{mode}` (averaged over {sub['seed'].nunique()} seeds)\n")
                md.append("| Strategy | Mean α (S / U) | All MSE_de ↓ | Seen MSE_de ↓ | Unseen MSE_de ↓ | All-5000 MSE ↓ | All Energy ↓ | Seen Resid PCC ↑ | Unseen Sens Sp ↑ |")
                md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for st, r in g.iterrows():
                    a_str = f"{r['mean_alpha_seen']:.3f} / {r['mean_alpha_unseen']:.3f}" if np.isfinite(r["mean_alpha_seen"]) else f"{r['mean_alpha_all']:.3f}"
                    md.append(
                        f"| {st} | {a_str} | {r['all_mse_de']:.5f} | {r['seen_mse_de']:.5f} | {r['unseen_mse_de']:.5f} | "
                        f"{r['all_mse_all']:.5f} | {r['all_energy']:.4f} | {r['seen_resid_pcc']:.4f} | {r['unseen_sens_sp']:.4f} |"
                    )
                md.append("")

        for csv_p in sorted(abl_dir.glob("exp64_lifting_factorial_*.csv")):
            df64 = pd.read_csv(csv_p)
            md.append(f"## Exp 6.4 — 2x3 Exact-Mean Lifting Factorial (`{csv_p.stem}`)\n")
            for coh in df64["cohort"].unique():
                sub = df64[df64["cohort"] == coh]
                md.append(f"### Cohort: `{coh}` ({int(sub['n_groups'].iloc[0])} groups)\n")
                md.append("| Mean Source | Single-Cell Mapping | MSE_de ↓ | MSE_all ↓ | R²_de (raw) ↑ | PrΔ_de50 ↑ | SignAcc ↑ | Energy ↓ | Sinkhorn ↓ | SC Var |")
                md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for _, r in sub.iterrows():
                    md.append(
                        f"| {r['mean_source']} | {r['mapping']} | {r['mse_de']:.5f} | {r['mse_all']:.5f} | {r['r2_de_raw']:.4f} | "
                        f"{r['pr_delta_de']:.4f} | {r['sign_acc_de']:.3f} | {r['energy_de']:.4f} | {r['sinkhorn_de']:.2f} | {r['sc_var']:.2f} |"
                    )
                md.append("")

    out_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote comprehensive report to {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "cache")
    ap.add_argument("--abl-dir", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "ablations")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "analysis")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--n-shuffles", type=int, default=1000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_models = [
        "celldrift", "celldrift_anchor", "celldrift_ungated", "celldrift_ungated_anchor", "celldrift_shared",
        "scgen", "cellot", "cellflow", "crisp", "chemcpa", "prnet", "squidiff",
    ]
    results_list = []

    # 1. Flagship Cohort T1: tahoe_rep:split2 Plate 14 (48 lines = 39 seen + 9 unseen)
    rep_dir = args.cache_root / f"tahoe_rep_split2_s{args.seed}"
    if rep_dir.exists():
        print("\n=== Analyzing T1: tahoe_rep:split2 Plate 14 (48 cell lines) ===", flush=True)
        b_rep = load_cohort_bundle(args.cache_root, [("tahoe_rep", "split2", "ood")], args.seed, plate_filter=14, models=all_models)
        print(f"  Loaded models: {b_rep['models']} | groups={len(b_rep['groups'])}", flush=True)
        results_list.append(analyze_bundle(b_rep, "tahoe_rep_p14", args.out_dir, n_shuffles=args.n_shuffles))

    # 2. Multi-Organ Cohort T2a: tahoe_clean3 5-Fold OOD (44 unseen lines across all 9 organs)
    c3_splits = ["split", "split2", "split3", "split4", "split5"]
    c3_ready = [s for s in c3_splits if (args.cache_root / f"tahoe_clean3_{s}_s{args.seed}").exists()]
    if c3_ready:
        print(f"\n=== Analyzing T2a: tahoe_clean3 {len(c3_ready)}-Fold OOD (unseen organs) ===", flush=True)
        b_c3_ood = load_cohort_bundle(args.cache_root, [("tahoe_clean3", s, "ood") for s in c3_ready], args.seed, plate_filter=None, models=all_models)
        print(f"  Loaded models: {b_c3_ood['models']} | groups={len(b_c3_ood['groups'])}", flush=True)
        results_list.append(analyze_bundle(b_c3_ood, "tahoe_clean3_5fold_ood", args.out_dir, n_shuffles=args.n_shuffles))

        # 3. Multi-Organ Cohort T2b: tahoe_clean3 5-Fold IID + OOD combined (seen + unseen across all 5 folds)
        c3_has_iid = all((args.cache_root / f"tahoe_clean3_{s}_s{args.seed}" / "truth_iid.npz").exists() for s in c3_ready)
        if c3_has_iid:
            print(f"\n=== Analyzing T2b: tahoe_clean3 {len(c3_ready)}-Fold IID + OOD combined ===", flush=True)
            targets_both = [(("tahoe_clean3", s, "ood")) for s in c3_ready] + [(("tahoe_clean3", s, "iid")) for s in c3_ready]
            b_c3_both = load_cohort_bundle(args.cache_root, targets_both, args.seed, plate_filter=None, models=all_models)
            print(f"  Loaded models: {b_c3_both['models']} | groups={len(b_c3_both['groups'])}", flush=True)
            results_list.append(analyze_bundle(b_c3_both, "tahoe_clean3_5fold_iid_ood", args.out_dir, n_shuffles=args.n_shuffles))

    write_markdown_report(results_list, args.abl_dir, args.out_dir / "SECTION6_REPORT.md")


if __name__ == "__main__":
    main()
