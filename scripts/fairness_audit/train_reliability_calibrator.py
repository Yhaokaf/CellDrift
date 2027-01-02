#!/usr/bin/env python3
"""Train leak-free Out-of-Context Reliability Calibrators (A1-A6) strictly on inner OOC data.

Supports:
  - Version I (Output-Space Reliability Shrinkage) with all 4 Section 8 losses:
      direct_risk, oracle_regression, energy_weighted_regression, normalized_excess_risk
  - Version II (Internal FiLM Reliability Gating) via differentiable 21-node exact FiLM risk
  - All 3 gene calibration panels (de50, top500, all) — strictly using INNER calibration labels
  - Automatic inner-fold CV selection of L2 regularization (zero outer test peeking!)
  - Equal-budget Validation-Tuned Best Constant & Validation-Tuned Expr-PCA tau baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.calibration import (  # noqa: E402
    CalibratedPredictor,
    build_gate_factory,
    fit_reliability_gate,
    select_l2_via_inner_cv,
)

# Canonical leak-free feature sets (NEVER include test DEGs or test labels)
SCGPT_DIST_COL = "d_scgpt_centroid"
SCGPT_CELL_DIST_COL = "d_scgpt_cell_mean"
EXPR_DIST_COL = "d_expr_pca128_cos"
MAHAL_DIST_COL = "d_expr_pca50_mahal"

DRUG_RELIABILITY_COLS = [
    "drug_tanimoto_min_dist",
    "log_dose",
    "drug_train_resp_mag_top500",
    "drug_train_cross_ctx_var",
    "drug_train_ctx_var_ratio",
    "drug_train_resp_consistency",
    "drug_train_dir_consistency",
]
DRUG_OOC_VAL_COLS = [
    "drug_ooc_val_alpha",
    "drug_ooc_val_excess_mse",
]
PRED_RELIABILITY_COLS_B = [
    "pred_r_hat_norm_top500",
    "pred_shared_norm_top500",
    "pred_rel_mag_proxy_top500",
    "pred_cos_shared_rhat_top500",
    "pred_cos_shared_rhat",
]
PRED_RELIABILITY_COLS_A = [f"refA_{c}" for c in PRED_RELIABILITY_COLS_B]


def attach_drug_ooc_val_features(
    df_cal: pd.DataFrame,
    df_target: Optional[pd.DataFrame] = None,
    ref_tag: str = "refB",
    panel: str = "de50",
    prior_strength: float = 5.0,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Compute leak-free Drug-specific Out-of-Context Validation features (Section 5.2).

    - For rows in `df_cal`: uses Leave-One-Inner-Fold-Out (other inner folds only!) so a drug's
      OOC validation stats NEVER use the same inner fold's labels.
    - For rows in `df_target` (outer test): uses ALL of `df_cal` (strictly outer train!).
    - For unseen drugs (not present in reference cal rows or `drug_is_seen == 0`): smoothly falls
      back to the empirical global OOC prior (zero leakage, zero NaNs).
    """
    df_cal_out = df_cal.copy()
    e_hh_all = df_cal_out[f"{ref_tag}_{panel}_e_hh"].to_numpy(dtype=np.float64)
    e_hr_all = df_cal_out[f"{ref_tag}_{panel}_e_hr"].to_numpy(dtype=np.float64)
    exc_all = e_hh_all - 2.0 * e_hr_all
    drugs_cal = df_cal_out["drug"].astype(str).to_numpy()
    folds_cal = df_cal_out["inner_fold"].to_numpy() if "inner_fold" in df_cal_out.columns else np.zeros(len(df_cal_out), dtype=int)

    def _compute_map(mask: np.ndarray) -> Tuple[Dict[str, Tuple[float, float]], float, float]:
        ehh = e_hh_all[mask]
        ehr = e_hr_all[mask]
        exc = exc_all[mask]
        drg = drugs_cal[mask]
        g_hh = float(np.mean(ehh)) if len(ehh) else 1e-6
        g_alpha = float(np.clip(np.sum(ehr) / max(float(np.sum(ehh)), 1e-12), 0.0, 1.0))
        g_exc = float(np.mean(exc)) if len(exc) else 0.0
        tmp = pd.DataFrame({"drug": drg, "ehh": ehh, "ehr": ehr, "exc": exc})
        agg = tmp.groupby("drug").agg(n=("ehh", "size"), sum_hh=("ehh", "sum"), sum_hr=("ehr", "sum"), sum_exc=("exc", "sum"))
        mp: Dict[str, Tuple[float, float]] = {}
        for d, r in agg.iterrows():
            a_eb = float(np.clip((r["sum_hr"] + prior_strength * g_alpha * g_hh) / max(r["sum_hh"] + prior_strength * g_hh, 1e-12), 0.0, 1.0))
            ex_eb = float((r["sum_exc"] + prior_strength * g_exc) / (r["n"] + prior_strength))
            mp[str(d)] = (a_eb, ex_eb)
        return mp, g_alpha, g_exc

    cal_a = np.zeros(len(df_cal_out), dtype=np.float64)
    cal_ex = np.zeros(len(df_cal_out), dtype=np.float64)
    uniq_folds = np.unique(folds_cal)
    if len(uniq_folds) >= 2:
        for f in uniq_folds:
            m_src = folds_cal != f
            m_dst = folds_cal == f
            mp, ga, ge = _compute_map(m_src)
            for idx in np.flatnonzero(m_dst):
                # If inner drug is held out in this fold, fall back to prior (mirrors outer unseen-drug deployment!)
                is_ud = bool(df_cal_out["is_inner_unseen_drug"].iloc[idx]) if "is_inner_unseen_drug" in df_cal_out.columns else False
                if is_ud or drugs_cal[idx] not in mp:
                    cal_a[idx], cal_ex[idx] = ga, ge
                else:
                    cal_a[idx], cal_ex[idx] = mp[drugs_cal[idx]]
    else:
        mp, ga, ge = _compute_map(np.ones(len(df_cal_out), dtype=bool))
        for idx in range(len(df_cal_out)):
            cal_a[idx], cal_ex[idx] = mp.get(drugs_cal[idx], (ga, ge))

    df_cal_out["drug_ooc_val_alpha"] = cal_a
    df_cal_out["drug_ooc_val_excess_mse"] = cal_ex

    df_tgt_out = None
    if df_target is not None:
        df_tgt_out = df_target.copy()
        mp_full, ga_full, ge_full = _compute_map(np.ones(len(df_cal_out), dtype=bool))
        d_tgt = df_tgt_out["drug"].astype(str).to_numpy()
        seen_tgt = df_tgt_out["drug_is_seen"].to_numpy(dtype=float) if "drug_is_seen" in df_tgt_out.columns else np.ones(len(df_tgt_out))
        ta = np.empty(len(df_tgt_out), dtype=np.float64)
        tex = np.empty(len(df_tgt_out), dtype=np.float64)
        for i in range(len(df_tgt_out)):
            if seen_tgt[i] < 0.5 or d_tgt[i] not in mp_full:
                ta[i], tex[i] = ga_full, ge_full
            else:
                ta[i], tex[i] = mp_full[d_tgt[i]]
        df_tgt_out["drug_ooc_val_alpha"] = ta
        df_tgt_out["drug_ooc_val_excess_mse"] = tex

    return df_cal_out, df_tgt_out


def get_gate_specs(ref_tag: str = "refB", include_seed_feats: bool = False) -> Dict[str, Tuple[str, List[str], List[str]]]:
    """Return ordered dictionary of gate_label -> (arch_key, dist_cols, other_cols)."""
    pcols = list(PRED_RELIABILITY_COLS_A if ref_tag == "refA" else PRED_RELIABILITY_COLS_B)
    if include_seed_feats:
        prefix = "refA_" if ref_tag == "refA" else ""
        pcols.extend([f"{prefix}pred_seed_var_top500", f"{prefix}pred_seed_disagreement"])
    drug_all = list(DRUG_RELIABILITY_COLS) + list(DRUG_OOC_VAL_COLS)

    return {
        "A1_global": ("A1_global", [], []),
        "A2_scgpt_cell": ("A2_single_scgpt", [SCGPT_CELL_DIST_COL], []),
        "A2_scgpt_centroid": ("A2_single_scgpt", [SCGPT_DIST_COL], []),
        "A2_expr_only": ("A2_single_expr", [EXPR_DIST_COL], []),
        "A2_mahal_only": ("A2_single_dist", [MAHAL_DIST_COL], []),
        "A3_dual_distance": ("A3_dual_distance", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], []),
        "A3_dual_centroid_expr": ("A3_dual_distance", [SCGPT_DIST_COL, EXPR_DIST_COL], []),
        "A4_drug_struct_only": ("A4_drug_aware", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], list(DRUG_RELIABILITY_COLS)),
        "A4_drug_ooc": ("A4_drug_aware", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], drug_all),
        "A4_pred_only": ("A4_drug_aware", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], pcols),
        "A4_drug_aware": ("A4_drug_aware", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], drug_all + pcols),
        "A5_factorized": ("A5_factorized", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], drug_all + pcols),
        "A6_nonlinear_monotone": ("A6_nonlinear_monotone", [SCGPT_CELL_DIST_COL, EXPR_DIST_COL], drug_all + pcols),
    }


def filter_available_cols(df: pd.DataFrame, cols: Sequence[str]) -> List[str]:
    out = []
    for c in cols:
        if c in df.columns and np.isfinite(df[c].to_numpy(dtype=float)).any():
            # Skip zero-variance features (e.g., tanimoto_min_dist=0 when all calibration drugs are seen)
            if float(np.nanstd(df[c].to_numpy(dtype=float))) > 1e-8:
                out.append(c)
    return out


def tune_constant_on_cal(
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    version: str = "output_space",
    internal_grid_alphas: Optional[np.ndarray] = None,
    internal_grid_mses: Optional[np.ndarray] = None,
) -> float:
    """Validation-Tuned Best Constant strictly on calibration set (same budget as learned gates)."""
    if version == "internal" and internal_grid_alphas is not None and internal_grid_mses is not None:
        mean_m = internal_grid_mses.mean(axis=0)
        return float(internal_grid_alphas[int(np.argmin(mean_m))])
    grid = np.linspace(0.0, 1.0, 101)
    mses = [float(np.mean(np.maximum(e_rr - 2.0 * a * e_hr + (a * a) * e_hh, 0.0))) for a in grid]
    return float(grid[int(np.argmin(mses))])


def tune_exp_tau_on_cal(
    dist_vals: np.ndarray,
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    tau_grid: Sequence[float] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0),
    version: str = "output_space",
    internal_grid_alphas: Optional[np.ndarray] = None,
    internal_grid_mses: Optional[np.ndarray] = None,
) -> float:
    """Validation-tuned tau for exponential gate exp(-tau * d) strictly on calibration set."""
    d_pos = np.maximum(np.nan_to_num(dist_vals, nan=0.0), 0.0)
    best_tau, best_mse = float(tau_grid[0]), float("inf")
    for tau in tau_grid:
        a = np.exp(-float(tau) * d_pos)
        if version == "internal" and internal_grid_alphas is not None and internal_grid_mses is not None:
            K = len(internal_grid_alphas)
            pos = np.clip(a, 0.0, 1.0) * (K - 1)
            i0 = np.clip(np.floor(pos).astype(int), 0, K - 2)
            fr = pos - i0
            ri = np.arange(len(a))
            m = float(np.mean((1.0 - fr) * internal_grid_mses[ri, i0] + fr * internal_grid_mses[ri, i0 + 1]))
        else:
            m = float(np.mean(np.maximum(e_rr - 2.0 * a * e_hr + (a * a) * e_hh, 0.0)))
        if m < best_mse:
            best_mse = m
            best_tau = float(tau)
    return best_tau


def train_all_calibrators_on_ooc(
    df_cal: pd.DataFrame,
    ref_tag: str = "refB",
    panel: str = "de50",
    loss_type: str = "direct_risk",
    version: str = "output_space",
    internal_grid_alphas: Optional[np.ndarray] = None,
    internal_grid_mses: Optional[np.ndarray] = None,
    regime_filter: str = "all",
    seed: int = 1327,
    l2_grid: Sequence[float] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
    gate_keys: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Fit all reliability calibrators (A1-A6 + equal-budget tuned constants) on df_cal."""
    if "drug_ooc_val_alpha" not in df_cal.columns:
        df_cal, _ = attach_drug_ooc_val_features(df_cal, None, ref_tag=ref_tag, panel=panel)

    if regime_filter == "unseen_ctx_only":
        mask = df_cal["is_inner_unseen_ctx"].to_numpy(dtype=bool)
    elif regime_filter == "unseen_drug_only":
        mask = df_cal["is_inner_unseen_drug"].to_numpy(dtype=bool)
    elif regime_filter == "dual_unseen_only":
        mask = (df_cal["is_inner_unseen_ctx"] | df_cal["is_inner_unseen_drug"]).to_numpy(dtype=bool)
    else:
        mask = np.ones(len(df_cal), dtype=bool)

    if mask.sum() < 20:
        mask = np.ones(len(df_cal), dtype=bool)

    sub = df_cal.loc[mask].reset_index(drop=True)
    e_rr = sub[f"{ref_tag}_{panel}_e_rr"].to_numpy(dtype=np.float64)
    e_hh = sub[f"{ref_tag}_{panel}_e_hh"].to_numpy(dtype=np.float64)
    e_hr = sub[f"{ref_tag}_{panel}_e_hr"].to_numpy(dtype=np.float64)

    ig_m_sub = internal_grid_mses[mask] if internal_grid_mses is not None else None
    eff_loss = "internal_spline_risk" if (version == "internal" and ig_m_sub is not None) else loss_type

    val_const = tune_constant_on_cal(e_rr, e_hh, e_hr, version=version, internal_grid_alphas=internal_grid_alphas, internal_grid_mses=ig_m_sub)
    val_expr_tau = tune_exp_tau_on_cal(
        sub[EXPR_DIST_COL].to_numpy(dtype=np.float64), e_rr, e_hh, e_hr,
        version=version, internal_grid_alphas=internal_grid_alphas, internal_grid_mses=ig_m_sub,
    )

    specs = get_gate_specs(ref_tag=ref_tag, include_seed_feats=False)
    use_keys = list(gate_keys) if gate_keys is not None else list(specs.keys())

    cv_col = "inner_fold" if "inner_fold" in sub.columns and sub["inner_fold"].nunique() >= 2 else "cell_type"
    fitted: Dict[str, CalibratedPredictor] = {}
    for gname in use_keys:
        arch, raw_dcols, raw_ocols = specs[gname]
        dcols = filter_available_cols(sub, raw_dcols)
        ocols = filter_available_cols(sub, raw_ocols)
        # Keep A1 as pure global; if distance col had zero variance, fall back safely
        n_drug_mod = len(filter_available_cols(sub, list(DRUG_RELIABILITY_COLS) + list(DRUG_OOC_VAL_COLS))) if arch == "A5_factorized" else None
        fac = build_gate_factory(arch, dcols, ocols, n_drug_mod=n_drug_mod)
        use_l2_grid = (0.0,) if arch == "A1_global" else l2_grid
        pred, best_l2, _ = select_l2_via_inner_cv(
            fac, sub, dcols, ocols, e_rr, e_hh, e_hr,
            cv_group_col=cv_col, l2_grid=use_l2_grid, loss_type=eff_loss, seed=seed,
            internal_grid_alphas=internal_grid_alphas if eff_loss == "internal_spline_risk" else None,
            internal_grid_mses=ig_m_sub if eff_loss == "internal_spline_risk" else None,
        )
        fitted[gname] = pred

    return {
        "val_tuned_const": val_const,
        "val_tuned_expr_tau": val_expr_tau,
        "fitted_gates": fitted,
        "n_cal_used": int(len(sub)),
        "regime_filter": regime_filter,
        "loss_type": eff_loss,
        "version": version,
        "ref_tag": ref_tag,
        "panel": panel,
    }


def save_calibrator_bundle(bundle: Dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ser = {
        "val_tuned_const": bundle["val_tuned_const"],
        "val_tuned_expr_tau": bundle["val_tuned_expr_tau"],
        "n_cal_used": bundle["n_cal_used"],
        "regime_filter": bundle["regime_filter"],
        "loss_type": bundle["loss_type"],
        "version": bundle["version"],
        "ref_tag": bundle["ref_tag"],
        "panel": bundle["panel"],
        "gates": {},
    }
    for k, cp in bundle["fitted_gates"].items():
        ser["gates"][k] = {
            "arch": cp.gate.gate_name,
            "state_dict": {kn: v.cpu() for kn, v in cp.gate.state_dict().items()},
            "scaler": cp.scaler.state_dict(),
            "dist_cols": cp.dist_cols,
            "other_cols": cp.other_cols,
            "loss_type": cp.loss_type,
            "l2_reg": cp.l2_reg,
            "train_loss": cp.train_loss,
            "meta": cp.meta,
        }
    torch.save(ser, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ooc-dir", required=True, help="Path to ooc_cal_{ds}_{split}_s{seed} directory.")
    ap.add_argument("--out-path", required=True)
    ap.add_argument("--ref-tag", default="refB", choices=["refA", "refB"])
    ap.add_argument("--panel", default="de50", choices=["de50", "top500", "all"])
    ap.add_argument("--loss-type", default="direct_risk", choices=["direct_risk", "oracle_regression", "energy_weighted_regression", "normalized_excess_risk"])
    ap.add_argument("--version", default="output_space", choices=["output_space", "internal"])
    ap.add_argument("--regime-filter", default="all", choices=["all", "unseen_ctx_only", "unseen_drug_only", "dual_unseen_only"])
    ap.add_argument("--seed", type=int, default=1327)
    args = ap.parse_args()

    ooc_dir = Path(args.ooc_dir)
    df_cal = pd.read_parquet(ooc_dir / "calibration_data.parquet")
    ig_a, ig_m = None, None
    if args.version == "internal" and (ooc_dir / "internal_film_grid.npz").exists():
        gz = np.load(ooc_dir / "internal_film_grid.npz")
        ig_a = gz["grid_alphas"]
        ig_m = gz[{"de50": "mse_de", "top500": "mse_top500", "all": "mse_all"}[args.panel]]

    bundle = train_all_calibrators_on_ooc(
        df_cal, ref_tag=args.ref_tag, panel=args.panel, loss_type=args.loss_type,
        version=args.version, internal_grid_alphas=ig_a, internal_grid_mses=ig_m,
        regime_filter=args.regime_filter, seed=args.seed,
    )
    save_calibrator_bundle(bundle, Path(args.out_path))
    print(f"[saved calibrator bundle] {args.out_path} | const={bundle['val_tuned_const']:.3f} expr_tau={bundle['val_tuned_expr_tau']:.2f}")
    for k, cp in bundle["fitted_gates"].items():
        print(f"  {k:24s} | params={cp.meta['n_params']:3d} | l2={cp.l2_reg:.4g} | {cp.meta['params']}")


if __name__ == "__main__":
    main()
