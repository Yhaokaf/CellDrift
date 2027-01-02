"""Transfer reliability geometry, Oracle decomposition, leak-free features, and gated transport.

Implements the core mathematical primitives for PertLift v3:
  1. Strict Shared vs Ungated decomposition (preserving identical drug encoding).
  2. Version I (Output-Space Reliability Shrinkage) & Version II (Internal FiLM Reliability Gating).
  3. Zero-retraining post-hoc Flow mean-preservation diagnostics (Centering, Exact-Mean Recalibration,
     and Nonnegative Simplex Projection).
  4. Multi-granularity Oracle reliability decomposition (Global, Context, Drug, Drug-Dose,
     Context x Drug, optional PCA Subspace) + two-way variance decomposition.
  5. Strict train-only ReliabilityFeatureExtractor (scGPT, Expression, Distributional, Drug with
     unseen-drug neighborhood fallback, and Inference-only Prediction features).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.utils.extmath import randomized_svd

from celldrift.transport import exact_mean_transport


# =============================================================================
# 1. Exact Risk Geometry & Oracle Reliability Solvers
# =============================================================================

def compute_group_geometry(
    r_hat: np.ndarray,
    r_true: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Compute exact per-group vector geometry and excess-risk quantities.

    For each row i (vector over G genes):
        e_rr[i] = ||r_true[i]||^2 / G
        e_hh[i] = ||r_hat[i]||^2 / G
        e_hr[i] = <r_hat[i], r_true[i]> / G
        excess_mse[i] = MSE(r_hat[i], r_true[i]) - MSE(0, r_true[i]) = e_hh[i] - 2 * e_hr[i]
    """
    r_hat_f = np.asarray(r_hat, dtype=np.float64)
    r_true_f = np.asarray(r_true, dtype=np.float64)
    if r_hat_f.ndim == 1:
        r_hat_f = r_hat_f[None, :]
        r_true_f = r_true_f[None, :]
    G = max(r_hat_f.shape[1], 1)

    e_rr = np.sum(r_true_f * r_true_f, axis=1) / G
    e_hh = np.sum(r_hat_f * r_hat_f, axis=1) / G
    e_hr = np.sum(r_hat_f * r_true_f, axis=1) / G

    norm_r = np.sqrt(np.maximum(e_rr * G, 0.0))
    norm_h = np.sqrt(np.maximum(e_hh * G, 0.0))

    denom_cos = norm_r * norm_h
    alignment = np.where(denom_cos > eps, (e_hr * G) / np.maximum(denom_cos, eps), 0.0)
    alignment = np.clip(alignment, -1.0, 1.0)

    rel_mag = np.where(norm_r > eps, norm_h / np.maximum(norm_r, eps), 0.0)
    excess_mse = e_hh - 2.0 * e_hr
    mse_ref = e_rr
    mse_full = np.maximum(e_rr + excess_mse, 0.0)

    # Zero-correction vectors cleanly receive alpha_oracle = 0.0 (zero gain, zero excess error)
    alpha_raw = np.where(e_hh > eps, e_hr / np.maximum(e_hh, eps), 0.0)
    alpha_oracle = np.clip(alpha_raw, 0.0, 1.0)
    mse_oracle = np.maximum(e_rr - 2.0 * alpha_oracle * e_hr + (alpha_oracle ** 2) * e_hh, 0.0)
    shrink_gain = np.maximum(mse_full - mse_oracle, 0.0)

    neg_transfer = excess_mse > 0.0
    over_corr = (norm_h > eps) & (norm_r > eps) & (rel_mag > 2.0 * alignment)
    pos_align_overcorr = (alignment > 0.0) & over_corr

    return {
        "e_rr": e_rr,
        "e_hh": e_hh,
        "e_hr": e_hr,
        "mse_ref": mse_ref,
        "mse_full": mse_full,
        "mse_oracle": mse_oracle,
        "excess_mse": excess_mse,
        "alignment": alignment,
        "rel_mag": rel_mag,
        "alpha_oracle": alpha_oracle,
        "shrink_gain": shrink_gain,
        "neg_transfer": neg_transfer,
        "over_corr": over_corr,
        "pos_align_overcorr": pos_align_overcorr,
    }


def eval_alpha_mse(
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    alpha: np.ndarray | float,
) -> np.ndarray:
    """Exact per-group MSE for linear output-space shrinkage alpha in [0, 1]."""
    a = np.asarray(alpha, dtype=np.float64)
    return np.maximum(e_rr - 2.0 * a * e_hr + (a ** 2) * e_hh, 0.0)


def solve_pooled_oracle_alpha(
    e_hr: np.ndarray,
    e_hh: np.ndarray,
    group_keys: Optional[Sequence] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Closed-form MSE-optimal pooled shrinkage in [0, 1] per group key (or global if None)."""
    hr = np.asarray(e_hr, dtype=np.float64)
    hh = np.asarray(e_hh, dtype=np.float64)
    n = len(hr)
    if group_keys is None:
        denom = float(np.sum(hh))
        a_glob = float(np.clip(np.sum(hr) / denom, 0.0, 1.0)) if denom > eps else 0.0
        return np.full(n, a_glob, dtype=np.float64)

    keys = np.asarray(group_keys)
    out = np.zeros(n, dtype=np.float64)
    # Group efficiently via pandas factorize (handles strings, ints, tuples)
    codes, uniques = pd.factorize(keys, sort=False)
    sum_hr = np.bincount(codes, weights=hr, minlength=len(uniques))
    sum_hh = np.bincount(codes, weights=hh, minlength=len(uniques))
    a_grp = np.where(sum_hh > eps, np.clip(sum_hr / np.maximum(sum_hh, eps), 0.0, 1.0), 0.0)
    out[:] = a_grp[codes]
    return out


def compute_oracle_hierarchy(
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    contexts: Sequence[str],
    drugs: Sequence[str],
    drug_doses: Optional[Sequence[str]] = None,
    eps: float = 1e-12,
) -> Dict[str, Dict[str, np.ndarray | float]]:
    """Compute closed-form Oracle shrinkage across all 5 granularities."""
    a_glob = solve_pooled_oracle_alpha(e_hr, e_hh, group_keys=None, eps=eps)
    a_ctx = solve_pooled_oracle_alpha(e_hr, e_hh, group_keys=contexts, eps=eps)
    a_drg = solve_pooled_oracle_alpha(e_hr, e_hh, group_keys=drugs, eps=eps)
    a_dd = (
        solve_pooled_oracle_alpha(e_hr, e_hh, group_keys=drug_doses, eps=eps)
        if drug_doses is not None
        else a_drg.copy()
    )
    a_cd = np.where(e_hh > eps, np.clip(e_hr / np.maximum(e_hh, eps), 0.0, 1.0), 0.0)

    levels = {
        "shared_zero": np.zeros_like(a_glob),
        "ungated_one": np.ones_like(a_glob),
        "oracle_global": a_glob,
        "oracle_context": a_ctx,
        "oracle_drug": a_drg,
        "oracle_drug_dose": a_dd,
        "oracle_context_drug": a_cd,
    }
    res: Dict[str, Dict[str, np.ndarray | float]] = {}
    mse_full_mean = float(np.mean(eval_alpha_mse(e_rr, e_hh, e_hr, 1.0)))
    mse_ref_mean = float(np.mean(e_rr))
    for name, a_vec in levels.items():
        m_vec = eval_alpha_mse(e_rr, e_hh, e_hr, a_vec)
        res[name] = {
            "alpha": a_vec,
            "mse_per_group": m_vec,
            "mse_mean": float(np.mean(m_vec)),
            "alpha_mean": float(np.mean(a_vec)),
            "alpha_std": float(np.std(a_vec)),
            "gain_vs_ungated": float(mse_full_mean - np.mean(m_vec)),
            "excess_vs_ref": float(np.mean(m_vec) - mse_ref_mean),
            "neg_transfer_rate": float(np.mean(m_vec > e_rr)),
        }
    return res


def compute_subspace_oracle(
    r_hat_full: np.ndarray,
    r_true_full: np.ndarray,
    pca_basis: np.ndarray,
    block_sizes: Sequence[int] = (16, 16, 32, 64),
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Exploratory low-rank PCA subspace Oracle (diagnostic only, Section 4.5).

    Decomposes r_hat and r_true along orthogonal train-PCA blocks plus residual complement
    and computes per-block global and per-group Oracle shrinkage ceilings on all-gene MSE.
    """
    U = np.asarray(pca_basis, dtype=np.float64)  # [G, R]
    H = np.asarray(r_hat_full, dtype=np.float64)  # [N, G]
    T = np.asarray(r_true_full, dtype=np.float64)  # [N, G]
    G = H.shape[1]

    zh = H @ U  # [N, R]
    zt = T @ U  # [N, R]
    H_res = H - zh @ U.T
    T_res = T - zt @ U.T

    blocks_h: List[np.ndarray] = []
    blocks_t: List[np.ndarray] = []
    cursor = 0
    for bs in block_sizes:
        end = min(cursor + int(bs), U.shape[1])
        if end > cursor:
            blocks_h.append(zh[:, cursor:end])
            blocks_t.append(zt[:, cursor:end])
            cursor = end
    if cursor < U.shape[1]:
        blocks_h.append(zh[:, cursor:])
        blocks_t.append(zt[:, cursor:])
    blocks_h.append(H_res)
    blocks_t.append(T_res)

    mse_ref = float(np.mean(np.sum(T * T, axis=1) / G))
    mse_full = float(np.mean(np.sum((H - T) ** 2, axis=1) / G))
    # Scalar global & per-group ceiling on full gene vector for direct comparison
    g_geom = compute_group_geometry(H, T, eps=eps)
    a_glob = solve_pooled_oracle_alpha(g_geom["e_hr"], g_geom["e_hh"], eps=eps)
    mse_scalar_glob = float(np.mean(eval_alpha_mse(g_geom["e_rr"], g_geom["e_hh"], g_geom["e_hr"], a_glob)))
    mse_scalar_cd = float(np.mean(g_geom["mse_oracle"]))

    # Block-level global and per-group Oracle (orthogonal blocks -> exact additive squared error!)
    err_blk_glob = np.zeros(H.shape[0], dtype=np.float64)
    err_blk_cd = np.zeros(H.shape[0], dtype=np.float64)
    blk_alphas_glob = []
    for bh, bt in zip(blocks_h, blocks_t):
        hh = np.sum(bh * bh, axis=1)
        hr = np.sum(bh * bt, axis=1)
        tt = np.sum(bt * bt, axis=1)
        ag = float(np.clip(np.sum(hr) / max(float(np.sum(hh)), eps), 0.0, 1.0)) if float(np.sum(hh)) > eps else 0.0
        blk_alphas_glob.append(ag)
        err_blk_glob += np.maximum(tt - 2.0 * ag * hr + (ag ** 2) * hh, 0.0)
        acd = np.where(hh > eps, np.clip(hr / np.maximum(hh, eps), 0.0, 1.0), 0.0)
        err_blk_cd += np.maximum(tt - 2.0 * acd * hr + (acd ** 2) * hh, 0.0)

    return {
        "mse_ref_all": mse_ref,
        "mse_full_all": mse_full,
        "mse_scalar_global_all": mse_scalar_glob,
        "mse_subspace_global_all": float(np.mean(err_blk_glob / G)),
        "mse_scalar_cd_all": mse_scalar_cd,
        "mse_subspace_cd_all": float(np.mean(err_blk_cd / G)),
        "n_blocks": len(blocks_h),
        "block_global_alphas": [round(x, 4) for x in blk_alphas_glob],
    }


def variance_decomposition_two_way(
    values: np.ndarray,
    contexts: Sequence[str],
    drugs: Sequence[str],
    weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Quantify variance shares of Context, Drug, and Context x Drug Interaction.

    Uses alternating weighted additive projection (exact balanced two-way ANOVA when design is
    complete, and unbiased least-squares additive fit when cells are unbalanced):
        y_{c,d} = mu + u_c + v_d + w_{c,d}
    Reports marginal R^2(Context), marginal R^2(Drug), joint additive R^2(Context + Drug),
    unique incremental Context share, unique incremental Drug share, and Interaction+Residual share.
    """
    y = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(y)
    y = y[valid]
    c_codes, c_uniq = pd.factorize(np.asarray(contexts)[valid], sort=False)
    d_codes, d_uniq = pd.factorize(np.asarray(drugs)[valid], sort=False)
    w = np.ones_like(y) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64)[valid], 1e-12)
    w = w / np.sum(w)

    mu = float(np.sum(w * y))
    ss_tot = float(np.sum(w * (y - mu) ** 2))
    if ss_tot <= 1e-15:
        return {
            "ss_tot": ss_tot,
            "r2_context_marginal": 0.0,
            "r2_drug_marginal": 0.0,
            "r2_additive_joint": 0.0,
            "r2_context_unique": 0.0,
            "r2_drug_unique": 0.0,
            "r2_interaction_residual": 0.0,
            "n_obs": int(len(y)),
            "n_contexts": int(len(c_uniq)),
            "n_drugs": int(len(d_uniq)),
        }

    # Marginal context fit
    wc = np.bincount(c_codes, weights=w, minlength=len(c_uniq))
    yc = np.bincount(c_codes, weights=w * y, minlength=len(c_uniq)) / np.maximum(wc, 1e-15)
    ss_res_c = float(np.sum(w * (y - yc[c_codes]) ** 2))
    r2_c = max(0.0, 1.0 - ss_res_c / ss_tot)

    # Marginal drug fit
    wd = np.bincount(d_codes, weights=w, minlength=len(d_uniq))
    yd = np.bincount(d_codes, weights=w * y, minlength=len(d_uniq)) / np.maximum(wd, 1e-15)
    ss_res_d = float(np.sum(w * (y - yd[d_codes]) ** 2))
    r2_d = max(0.0, 1.0 - ss_res_d / ss_tot)

    # Exact weighted alternating projections for additive model mu + u_c + v_d
    u = np.zeros(len(c_uniq), dtype=np.float64)
    v = np.zeros(len(d_uniq), dtype=np.float64)
    y_cent = y - mu
    for _ in range(60):
        res_c = y_cent - v[d_codes]
        u = np.bincount(c_codes, weights=w * res_c, minlength=len(c_uniq)) / np.maximum(wc, 1e-15)
        u -= float(np.sum(wc * u))
        res_d = y_cent - u[c_codes]
        v = np.bincount(d_codes, weights=w * res_d, minlength=len(d_uniq)) / np.maximum(wd, 1e-15)
        v -= float(np.sum(wd * v))
    pred_add = mu + u[c_codes] + v[d_codes]
    ss_res_add = float(np.sum(w * (y - pred_add) ** 2))
    r2_add = max(0.0, 1.0 - ss_res_add / ss_tot)

    return {
        "ss_tot": ss_tot,
        "r2_context_marginal": r2_c,
        "r2_drug_marginal": r2_d,
        "r2_additive_joint": r2_add,
        "r2_context_unique": max(0.0, r2_add - r2_d),
        "r2_drug_unique": max(0.0, r2_add - r2_c),
        "r2_interaction_residual": max(0.0, 1.0 - r2_add),
        "n_obs": int(len(y)),
        "n_contexts": int(len(c_uniq)),
        "n_drugs": int(len(d_uniq)),
    }


# =============================================================================
# 2. Version I (Output-Space) & Version II (Internal) Reliability Gating + Flow Diagnostics
# =============================================================================

def output_space_shrinkage(
    q_shared: torch.Tensor | np.ndarray,
    q_full: torch.Tensor | np.ndarray,
    alpha: torch.Tensor | np.ndarray | float,
) -> torch.Tensor | np.ndarray:
    """Version I: Output-Space Reliability Shrinkage.

        q_calibrated = q_shared + alpha * (q_full - q_shared)

    Guarantees non-negativity whenever q_shared >= 0, q_full >= 0, and alpha in [0, 1].
    """
    if isinstance(q_shared, torch.Tensor):
        a = torch.as_tensor(alpha, device=q_shared.device, dtype=q_shared.dtype).clamp(0.0, 1.0)
        return (q_shared + a * (q_full - q_shared)).clamp(min=0.0)
    a_np = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    return np.maximum(np.asarray(q_shared, dtype=np.float32) + a_np * (np.asarray(q_full, dtype=np.float32) - np.asarray(q_shared, dtype=np.float32)), 0.0)


def nonnegative_simplex_mean_projection(
    x: torch.Tensor,
    target_mean: torch.Tensor,
    n_iters: int = 24,
) -> torch.Tensor:
    """Exact Euclidean projection of each gene column onto {y >= 0, mean(y) == target_mean}.

    For each gene g independently, finds scalar Lagrange multiplier lam_g such that:
        mean_i(ReLU(x_{i,g} + lam_g)) == target_mean_g
    using monotone vectorized bisection. Guarantees:
      - y >= 0 everywhere
      - mean_i(y_{i,g}) == target_mean_g to < 1e-5 whenever target_mean_g >= 0
      - minimum L2 distortion to x among all nonnegative mean-matching distributions.
    """
    mu_t = target_mean.clamp(min=0.0)
    if mu_t.ndim == 1:
        mu_t = mu_t.unsqueeze(0)  # [1, G]

    # Fast exact handle for zero-target genes
    zero_mask = mu_t <= 1e-8  # [1, G]
    # Bracket lam_g: at lo = -max(x) - 1, ReLU(x + lo) == 0 <= mu_t;
    # at hi = mu_t - min(x) + 1, mean(ReLU(x + hi)) >= mu_t.
    lo = -x.max(dim=0, keepdim=True).values - 1.0
    hi = mu_t - x.min(dim=0, keepdim=True).values + 1.0
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        m_mid = F.relu(x + mid).mean(dim=0, keepdim=True)
        too_low = m_mid < mu_t
        lo = torch.where(too_low, mid, lo)
        hi = torch.where(too_low, hi, mid)
    lam = 0.5 * (lo + hi)
    y = F.relu(x + lam)
    if zero_mask.any():
        y = torch.where(zero_mask.expand_as(y), torch.zeros_like(y), y)
    return y


@torch.no_grad()
def encode_strict_components(
    model,
    FM_c: torch.Tensor,
    drug_id: int,
    dose: float,
    respect_drug_alpha: bool = True,
) -> Dict[str, torch.Tensor]:
    """Extract strictly aligned Shared vs Ungated vs Original-Gated population shifts.

    Key protocol guarantee (Section 4.6):
      `delta_shared_strict` uses `encode_drug(..., struct_only=False)` so its drug encoding
      (`h_struct + h_id` modulated by `doser`) is BIT-FOR-BIT IDENTICAL to `delta_ungated`.
      Only cell-dependent terms (`FiLM`, `spec_head`, `cell_base_head`) are turned off.
      We also return `delta_shared_stage1` (`struct_only=True`) solely for explicit audit comparison.
    """
    device = FM_c.device
    N = FM_c.shape[0]
    e0_norm = F.normalize(FM_c, p=2, dim=-1)
    d_t = torch.tensor([drug_id], dtype=torch.long, device=device)
    ds_t = torch.tensor([float(dose)], dtype=torch.float32, device=device)

    # Full drug encoding (identical across strict_shared, ungated, and gated)
    h_d_full = model.encode_drug(d_t, ds_t, struct_only=False)  # [1, H]
    delta_shared_strict = model.shared_head(h_d_full)  # [1, G]

    # Stage-1 struct-only drug encoding (only for diagnosing stage1_shared_only discrepancy)
    h_d_s1 = model.encode_drug(d_t, ds_t, struct_only=(model.stage1_struct_only and model.use_fingerprints))
    delta_shared_stage1 = model.shared_head(h_d_s1)  # [1, G]

    alpha_drug = (
        model.compute_drug_manifold_alpha(d_t).to(dtype=FM_c.dtype)
        if respect_drug_alpha
        else torch.ones((1, 1), device=device, dtype=FM_c.dtype)
    )
    h_c = model.fm_encoder(e0_norm)  # [N, H]
    gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
    tg = 0.5 * torch.tanh(gamma)
    tb = 0.5 * torch.tanh(beta)

    def _eval_with_alpha_cell(a_cell: torch.Tensor) -> torch.Tensor:
        a_j = a_cell * alpha_drug
        h_int = (1.0 + a_j * tg) * h_d_full + a_j * tb
        d_spec = (a_j * model.spec_head(h_int)).mean(dim=0, keepdim=True)
        if model.use_fingerprints:
            df = torch.log1p(torch.full((N, 1), max(float(dose), 0.0), device=device, dtype=FM_c.dtype))
            d_cell = (a_cell * model.cell_base_head(torch.cat([h_c, df], dim=-1))).mean(dim=0, keepdim=True)
            return delta_shared_strict + d_cell + d_spec
        return delta_shared_strict + d_spec

    ones_cell = torch.ones((N, 1), device=device, dtype=FM_c.dtype)
    delta_ungated = _eval_with_alpha_cell(ones_cell)

    sim_max = (e0_norm @ model.train_centroids.T).max(dim=-1, keepdim=True).values
    d_cos = (1.0 - sim_max).clamp(min=0.0)
    a_orig = torch.exp(-model.ood_tau * d_cos) if model.ood_tau > 0 else ones_cell
    delta_orig_gated = _eval_with_alpha_cell(a_orig)

    return {
        "delta_shared_strict": delta_shared_strict.squeeze(0),
        "delta_shared_stage1": delta_shared_stage1.squeeze(0),
        "delta_ungated": delta_ungated.squeeze(0),
        "delta_orig_gated": delta_orig_gated.squeeze(0),
        "alpha_orig_mean": a_orig.mean(),
        "alpha_drug": alpha_drug.squeeze(),
    }


@torch.no_grad()
def predict_internal_gated(
    model,
    X_c: torch.Tensor,
    FM_c: torch.Tensor,
    drug_id: int,
    dose: float,
    alpha_cell: float | torch.Tensor,
    use_flow: bool = False,
    steps: int = 4,
    flow_postproc: str = "none",
    respect_drug_alpha: bool = True,
    batch_size: int = 512,
) -> torch.Tensor:
    """Version II: Internal Reliability Gating (+ Section 14 post-hoc Flow diagnostics).

    `alpha_cell` can be a Python float (population-level alpha_{c,d}) or a Tensor of shape [N, 1]
    (cell-level alpha_{i,d}).
    `flow_postproc` in {"none", "residual_center", "exact_mean_recal", "simplex_proj"}.
    """
    device = X_c.device
    N = X_c.shape[0]
    mu0 = X_c.mean(dim=0, keepdim=True)
    if isinstance(alpha_cell, torch.Tensor):
        a_cell = alpha_cell.to(device=device, dtype=X_c.dtype).reshape(N, 1).clamp(0.0, 1.0)
    else:
        a_cell = torch.full((N, 1), float(np.clip(alpha_cell, 0.0, 1.0)), device=device, dtype=X_c.dtype)

    e0_norm = F.normalize(FM_c, p=2, dim=-1)
    d_t = torch.tensor([drug_id], dtype=torch.long, device=device)
    ds_t = torch.tensor([float(dose)], dtype=torch.float32, device=device)
    h_d = model.encode_drug(d_t, ds_t, struct_only=False)
    d_sh = model.shared_head(h_d)
    a_dr = (
        model.compute_drug_manifold_alpha(d_t).to(dtype=X_c.dtype)
        if respect_drug_alpha
        else torch.ones((1, 1), device=device, dtype=X_c.dtype)
    )
    a_joint = a_cell * a_dr

    h_c = model.fm_encoder(e0_norm)
    gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
    h_int = (1.0 + a_joint * 0.5 * torch.tanh(gamma)) * h_d + a_joint * 0.5 * torch.tanh(beta)

    deltas = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        d_spec = a_joint[st:ed] * model.spec_head(h_int[st:ed])
        if model.use_fingerprints:
            df = torch.log1p(torch.full((ed - st, 1), max(float(dose), 0.0), device=device, dtype=X_c.dtype))
            d_cell = a_cell[st:ed] * model.cell_base_head(torch.cat([h_c[st:ed], df], dim=-1))
            deltas.append(d_sh + d_cell + d_spec)
        else:
            deltas.append(d_sh + d_spec)
    delta_pool = torch.cat(deltas, dim=0).mean(dim=0, keepdim=True)
    mu_hat = F.relu(mu0 + delta_pool)

    x_anc_all = exact_mean_transport(X_c, mu0, mu_hat)
    if not use_flow:
        return x_anc_all

    dt = 1.0 / max(int(steps), 1)
    dz_all = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        x0 = X_c[st:ed]
        x_anc = x_anc_all[st:ed]
        h_b = h_int[st:ed]
        a_b = a_joint[st:ed]
        B = ed - st
        z0 = (x0 - mu0) @ model.pca_basis
        z_anc = (x_anc - mu0) @ model.pca_basis
        z_cur = z0.clone()
        dz_refine = torch.zeros_like(z0)
        base_z = z_anc - z0
        for s in range(steps):
            ts = torch.full((B,), s * dt, device=device, dtype=x0.dtype)
            v1 = a_b * model.subspace_vel(torch.cat([z_cur, h_b, model.time_emb(ts)], dim=-1))
            tm = torch.full((B,), (s + 0.5) * dt, device=device, dtype=x0.dtype)
            z_mid = z_cur + 0.5 * dt * (base_z + v1)
            v2 = a_b * model.subspace_vel(torch.cat([z_mid, h_b, model.time_emb(tm)], dim=-1))
            z_cur = z_cur + dt * (base_z + v2)
            dz_refine = dz_refine + dt * v2
        dz_all.append(dz_refine)
    dz_cat = torch.cat(dz_all, dim=0)

    if flow_postproc == "none":
        return F.relu(x_anc_all + dz_cat @ model.pca_basis.T)
    elif flow_postproc == "residual_center":
        dz_c = dz_cat - dz_cat.mean(dim=0, keepdim=True)
        return F.relu(x_anc_all + dz_c @ model.pca_basis.T)
    elif flow_postproc == "exact_mean_recal":
        x_raw = F.relu(x_anc_all + dz_cat @ model.pca_basis.T)
        return exact_mean_transport(x_raw, x_raw.mean(dim=0, keepdim=True), mu_hat)
    elif flow_postproc == "simplex_proj":
        x_raw = x_anc_all + (dz_cat - dz_cat.mean(dim=0, keepdim=True)) @ model.pca_basis.T
        return nonnegative_simplex_mean_projection(x_raw, mu_hat)
    else:
        raise ValueError(f"Unknown flow_postproc={flow_postproc!r}")


# =============================================================================
# 3. Leak-Free Reliability Feature Extractor (Section 5)
# =============================================================================

def _rbf_mmd2_unbiased(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """Fast unbiased RBF MMD^2 between two low-dim cell clouds X [n, d], Y [m, d]."""
    n, m = len(X), len(Y)
    if n < 2 or m < 2:
        return 0.0
    inv_2s2 = 1.0 / max(2.0 * sigma * sigma, 1e-8)
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True)
    dxx = np.maximum(x2 + x2.T - 2.0 * (X @ X.T), 0.0)
    dyy = np.maximum(y2 + y2.T - 2.0 * (Y @ Y.T), 0.0)
    dxy = np.maximum(x2 + y2.T - 2.0 * (X @ Y.T), 0.0)
    kxx = np.exp(-dxx * inv_2s2)
    kyy = np.exp(-dyy * inv_2s2)
    kxy = np.exp(-dxy * inv_2s2)
    np.fill_diagonal(kxx, 0.0)
    np.fill_diagonal(kyy, 0.0)
    mmd2 = kxx.sum() / (n * (n - 1)) + kyy.sum() / (m * (m - 1)) - 2.0 * kxy.mean()
    return float(max(mmd2, 0.0))


def _gaussian_bures_w2(mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray) -> float:
    """2-Wasserstein distance between two low-dim Gaussians N(mu1, cov1) and N(mu2, cov2)."""
    dm = float(np.sum((mu1 - mu2) ** 2))
    # Symmetrized trace term using eigendecomposition (fast & stable for d <= 20)
    w1, v1 = np.linalg.eigh(0.5 * (cov1 + cov1.T))
    w1 = np.maximum(w1, 0.0)
    s1 = (v1 * np.sqrt(w1)) @ v1.T
    mid = s1 @ (0.5 * (cov2 + cov2.T)) @ s1
    wm = np.maximum(np.linalg.eigvalsh(0.5 * (mid + mid.T)), 0.0)
    bures = float(np.trace(cov1) + np.trace(cov2) - 2.0 * np.sum(np.sqrt(wm)))
    return float(np.sqrt(max(dm + max(bures, 0.0), 0.0)))


@dataclass
class ReliabilityFeatureExtractor:
    """Fits strictly on training cells & training groups; zero test/OOD leakage.

    Supports:
      - Cellular Context Features (scGPT, Expression PCA/Pseudobulk/Mahalanobis, Distributional MMD/W2/CovFrob)
      - Drug Features (RDKit/Morgan Tanimoto, Dose, Train cross-context variability & consistency,
        with automatic Tanimoto-weighted k-NN fallback for unseen drugs!)
      - Inference-time Prediction-dependent Features (correction norms, ratio, cosine, optional seed variance)
    """

    seed: int = 1327
    knn_k: int = 3
    mmd_max_cells: int = 256
    unseen_drug_knn: int = 5

    def fit(
        self,
        train_ctrl_pools: Dict[str, Dict[str, np.ndarray]],
        pca_fit_X: np.ndarray,
        train_drug_deltas_by_drug: Dict[str, List[np.ndarray]],
        d2i: Dict[str, int],
        drug_fp_mat: Optional[np.ndarray] = None,
        drug_rdkit_mat: Optional[np.ndarray] = None,
        train_drug_names: Optional[Sequence[str]] = None,
        train_top500_idx: Optional[np.ndarray] = None,
    ) -> "ReliabilityFeatureExtractor":
        rng = np.random.default_rng(self.seed)

        # 1. Strict train-only PCA (128, 50, 20 PCs)
        X_fit = np.asarray(pca_fit_X, dtype=np.float32)
        self.pca_mean = X_fit.mean(axis=0, keepdims=True).astype(np.float32)
        Xc = X_fit - self.pca_mean
        n_pcs = min(128, Xc.shape[1], max(Xc.shape[0] - 1, 1))
        _, svals, Vt = randomized_svd(Xc, n_components=n_pcs, n_iter=4, random_state=self.seed)
        self.basis_128 = Vt.T.astype(np.float32)  # [G, n_pcs]
        self.basis_50 = self.basis_128[:, : min(50, n_pcs)]
        self.basis_20 = self.basis_128[:, : min(20, n_pcs)]
        # Component stds from training PCA fit (for standardized Euclidean distance)
        comp_var = (svals ** 2) / max(Xc.shape[0] - 1, 1)
        self.pca_std_128 = np.sqrt(np.maximum(comp_var, 1e-6)).astype(np.float32)

        # 2. Per-training-context control centroids, covariances, and subsamples
        self.train_ct_names = sorted(train_ctrl_pools.keys())
        sc_cents = []
        ex_means = []
        z50_subs = []
        z20_means = []
        z20_covs = []
        for ct in self.train_ct_names:
            cp = train_ctrl_pools[ct]
            FM_c = np.asarray(cp["FM"], dtype=np.float32)
            X_c = np.asarray(cp["X"], dtype=np.float32)
            c_bar = FM_c.mean(axis=0)
            c_bar = c_bar / (np.linalg.norm(c_bar) + 1e-8)
            sc_cents.append(c_bar)
            mu0 = X_c.mean(axis=0)
            ex_means.append(mu0)

            sub_n = min(len(X_c), self.mmd_max_cells)
            idx = rng.choice(len(X_c), size=sub_n, replace=False) if len(X_c) > sub_n else np.arange(len(X_c))
            z50_c = (X_c[idx] - self.pca_mean) @ self.basis_50
            z50_subs.append(z50_c.astype(np.float32))
            z20_c = z50_c[:, : self.basis_20.shape[1]]
            z20_means.append(z20_c.mean(axis=0).astype(np.float64))
            cov20 = np.cov(z20_c, rowvar=False) if len(z20_c) > 2 else np.eye(z20_c.shape[1]) * 1e-3
            if cov20.ndim == 0:
                cov20 = np.array([[float(cov20)]])
            z20_covs.append(cov20.astype(np.float64))

        self.train_scgpt_centroids = np.stack(sc_cents, axis=0).astype(np.float32)  # [K, D_fm]
        self.train_expr_means = np.stack(ex_means, axis=0).astype(np.float32)  # [K, G]
        self.train_expr_unit = self.train_expr_means / (np.linalg.norm(self.train_expr_means, axis=1, keepdims=True) + 1e-8)
        self.train_z128 = (self.train_expr_means - self.pca_mean) @ self.basis_128
        self.train_z128_unit = self.train_z128 / (np.linalg.norm(self.train_z128, axis=1, keepdims=True) + 1e-8)
        self.train_z128_std = self.train_z128 / self.pca_std_128[None, :]
        self.train_z50 = self.train_z128[:, : self.basis_50.shape[1]]
        self.train_z50_unit = self.train_z50 / (np.linalg.norm(self.train_z50, axis=1, keepdims=True) + 1e-8)
        self.train_z50_subs = z50_subs
        self.train_z20_means = np.stack(z20_means, axis=0)
        self.train_z20_covs = z20_covs

        # Regularized Mahalanobis inverse covariance over training context centroids in 50-PC space
        if len(self.train_z50) >= 3:
            c_mu = self.train_z50.mean(axis=0, keepdims=True)
            diff = (self.train_z50 - c_mu).astype(np.float64)
            cov_ct = (diff.T @ diff) / max(len(self.train_z50) - 1, 1)
            tr_scale = float(np.trace(cov_ct)) / max(cov_ct.shape[0], 1)
            # Shrinkage covariance (Ledoit-Wolf style 0.25 shrinkage to scaled identity)
            cov_reg = 0.75 * cov_ct + 0.25 * max(tr_scale, 1e-4) * np.eye(cov_ct.shape[0])
            self.mahal_inv50 = np.linalg.inv(cov_reg).astype(np.float64)
        else:
            self.mahal_inv50 = np.eye(self.basis_50.shape[1], dtype=np.float64)

        # Calibration bandwidth for scGPT local density & RBF MMD (strictly from train pairwise distances)
        if len(self.train_scgpt_centroids) >= 2:
            s_mat = self.train_scgpt_centroids @ self.train_scgpt_centroids.T
            d_mat = np.clip(1.0 - s_mat, 0.0, None)
            np.fill_diagonal(d_mat, np.nan)
            self.scgpt_density_bw = float(np.nanmedian(d_mat))
            if not np.isfinite(self.scgpt_density_bw) or self.scgpt_density_bw < 1e-4:
                self.scgpt_density_bw = 0.02
        else:
            self.scgpt_density_bw = 0.02

        if len(self.train_z50) >= 2:
            d50 = np.linalg.norm(self.train_z50[:, None, :] - self.train_z50[None, :, :], axis=-1)
            tri = d50[np.triu_indices_from(d50, k=1)]
            self.mmd_sigma = float(np.median(tri)) if len(tri) > 0 and np.median(tri) > 1e-4 else 10.0
        else:
            self.mmd_sigma = 10.0

        # 3. Strict train-only Drug reliability statistics & structural similarity matrices
        self.d2i = dict(d2i)
        self.train_top500_idx = (
            np.asarray(train_top500_idx, dtype=np.int64)
            if train_top500_idx is not None
            else np.arange(self.train_expr_means.shape[1], dtype=np.int64)
        )
        seen_names = sorted(train_drug_names) if train_drug_names is not None else sorted(train_drug_deltas_by_drug.keys())
        self.seen_drug_names = set(seen_names)
        self.train_drug_indices = np.array([self.d2i[d] for d in seen_names if d in self.d2i], dtype=np.int64)

        self.drug_train_stats: Dict[str, Dict[str, float]] = {}
        stat_keys = [
            "drug_train_resp_mag",
            "drug_train_resp_mag_top500",
            "drug_train_cross_ctx_var",
            "drug_train_ctx_var_ratio",
            "drug_train_resp_consistency",
            "drug_train_dir_consistency",
        ]
        all_stats_rows = []
        for d_name, d_list in train_drug_deltas_by_drug.items():
            if len(d_list) == 0:
                continue
            mat = np.stack(d_list, axis=0).astype(np.float64)  # [K_d, G]
            mean_d = mat.mean(axis=0)
            resp_mag = float(np.linalg.norm(mean_d) / np.sqrt(mat.shape[1]))
            resp_mag_500 = float(np.linalg.norm(mean_d[self.train_top500_idx]) / np.sqrt(len(self.train_top500_idx)))
            if len(mat) >= 2:
                dev = mat - mean_d[None, :]
                cross_var = float(np.mean(np.sum(dev * dev, axis=1) / mat.shape[1]))
                # Cosine consistency to drug mean response (on train_top500 to avoid dead-gene dilution)
                m_sub = mat[:, self.train_top500_idx]
                mu_sub = mean_d[self.train_top500_idx]
                mu_n = float(np.linalg.norm(mu_sub))
                row_n = np.linalg.norm(m_sub, axis=1)
                cos_v = np.where((row_n > 1e-8) & (mu_n > 1e-8), (m_sub @ mu_sub) / np.maximum(row_n * mu_n, 1e-8), 0.0)
                resp_cons = float(np.mean(cos_v))
                # Sign direction consistency on strongest 50 genes of this drug's training mean
                top_g = np.argsort(-np.abs(mean_d))[: min(50, len(mean_d))]
                dir_cons = float(np.mean(np.sign(mat[:, top_g]) == np.sign(mean_d[None, top_g])))
            else:
                cross_var = 0.0
                resp_cons = 0.5
                dir_cons = 0.5
            ctx_ratio = float(np.sqrt(max(cross_var, 0.0)) / (resp_mag + 1e-6))
            st = {
                "drug_train_resp_mag": resp_mag,
                "drug_train_resp_mag_top500": resp_mag_500,
                "drug_train_cross_ctx_var": cross_var,
                "drug_train_ctx_var_ratio": ctx_ratio,
                "drug_train_resp_consistency": resp_cons,
                "drug_train_dir_consistency": dir_cons,
                "drug_n_train_ctx": float(len(mat)),
            }
            self.drug_train_stats[d_name] = st
            all_stats_rows.append(st)

        # Fallback global median of training drug stats (used only if fingerprints absent)
        if all_stats_rows:
            self.global_drug_fallback = {
                k: float(np.median([r[k] for r in all_stats_rows])) for k in stat_keys
            }
            self.global_drug_fallback["drug_n_train_ctx"] = 0.0
        else:
            self.global_drug_fallback = {k: 0.0 for k in stat_keys}
            self.global_drug_fallback["drug_n_train_ctx"] = 0.0

        # Structural similarity matrices (all drugs -> seen training drugs)
        self.tanimoto_to_train: Optional[np.ndarray] = None
        self.rdkit_cos_to_train: Optional[np.ndarray] = None
        self.train_drug_stat_order = [d for d in seen_names if d in self.d2i]
        tr_idx = np.array([self.d2i[d] for d in self.train_drug_stat_order], dtype=np.int64)
        if drug_fp_mat is not None and len(tr_idx) > 0:
            fp = np.nan_to_num(np.asarray(drug_fp_mat, dtype=np.float32), nan=0.0)
            fp_tr = fp[tr_idx]
            inter = fp @ fp_tr.T
            s_all = fp.sum(axis=1, keepdims=True)
            s_tr = fp_tr.sum(axis=1, keepdims=True).T
            union = np.maximum(s_all + s_tr - inter, 1e-6)
            self.tanimoto_to_train = np.clip(inter / union, 0.0, 1.0).astype(np.float32)

        if drug_rdkit_mat is not None and len(tr_idx) > 0:
            rk = np.nan_to_num(np.asarray(drug_rdkit_mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            r_mean = rk[tr_idx].mean(axis=0, keepdims=True)
            r_std = np.maximum(rk[tr_idx].std(axis=0, keepdims=True), 1e-5)
            rk_z = np.clip((rk - r_mean) / r_std, -5.0, 5.0)
            rk_u = rk_z / (np.linalg.norm(rk_z, axis=1, keepdims=True) + 1e-8)
            self.rdkit_cos_to_train = np.clip(rk_u @ rk_u[tr_idx].T, -1.0, 1.0).astype(np.float32)

        return self

    def extract_context_features(self, X_c: np.ndarray, FM_c: np.ndarray) -> Dict[str, float]:
        """Compute all cellular context reliability features for a target control pool."""
        X_arr = np.asarray(X_c, dtype=np.float32)
        FM_arr = np.asarray(FM_c, dtype=np.float32)
        K = len(self.train_scgpt_centroids)
        k3 = min(3, K)
        k5 = min(5, K)

        # A. scGPT representation distances
        e_u = FM_arr / (np.linalg.norm(FM_arr, axis=1, keepdims=True) + 1e-8)
        sim_cells = e_u @ self.train_scgpt_centroids.T  # [N_c, K]
        d_cells_min = np.clip(1.0 - sim_cells.max(axis=1), 0.0, None)
        d_scgpt_cell_mean = float(d_cells_min.mean())
        d_scgpt_cell_med = float(np.median(d_cells_min))
        alpha_orig_25 = float(np.exp(-25.0 * d_cells_min).mean())

        c_bar = FM_arr.mean(axis=0)
        c_bar = c_bar / (np.linalg.norm(c_bar) + 1e-8)
        d_cent_all = np.clip(1.0 - (c_bar @ self.train_scgpt_centroids.T), 0.0, None)
        d_cent_sorted = np.sort(d_cent_all)
        d_scgpt_centroid = float(d_cent_sorted[0])
        d_scgpt_knn3 = float(d_cent_sorted[:k3].mean())
        d_scgpt_knn5 = float(d_cent_sorted[:k5].mean())
        # Local density (higher = more training support; we also store neg log density as distance!)
        scgpt_density = float(np.mean(np.exp(-((d_cent_all / max(self.scgpt_density_bw, 1e-4)) ** 2))))
        d_scgpt_neg_log_density = float(-np.log(max(scgpt_density, 1e-12)))

        # B. Gene expression distances
        mu0 = X_arr.mean(axis=0)
        mu0_u = mu0 / (np.linalg.norm(mu0) + 1e-8)
        d_expr_gene_cos = float(max(0.0, 1.0 - float((mu0_u @ self.train_expr_unit.T).max())))

        z128 = ((mu0[None, :] - self.pca_mean) @ self.basis_128)[0]  # [128]
        z128_u = z128 / (np.linalg.norm(z128) + 1e-8)
        d_expr_pca128_cos_all = np.clip(1.0 - (z128_u @ self.train_z128_unit.T), 0.0, None)
        d_expr_pca128_cos = float(d_expr_pca128_cos_all.min())
        d_expr_pca128_cos_knn3 = float(np.sort(d_expr_pca128_cos_all)[:k3].mean())
        d_expr_pca128_l2 = float(np.linalg.norm(self.train_z128 - z128[None, :], axis=1).min())
        z128_std = z128 / self.pca_std_128
        d_expr_pca128_std_l2 = float(np.linalg.norm(self.train_z128_std - z128_std[None, :], axis=1).min())

        z50 = z128[: self.basis_50.shape[1]]
        z50_u = z50 / (np.linalg.norm(z50) + 1e-8)
        d_expr_pca50_cos = float(max(0.0, 1.0 - float((z50_u @ self.train_z50_unit.T).max())))
        d50_l2_all = np.linalg.norm(self.train_z50 - z50[None, :], axis=1)
        nn_idx = int(np.argmin(d50_l2_all))
        d_expr_pca50_l2 = float(d50_l2_all[nn_idx])

        # Regularized Mahalanobis distance to nearest training context centroid (50-PC)
        diffs50 = (self.train_z50 - z50[None, :]).astype(np.float64)  # [K, 50]
        mahal_sq = np.einsum("ki,ij,kj->k", diffs50, self.mahal_inv50, diffs50)
        d_expr_pca50_mahal = float(np.sqrt(max(float(mahal_sq.min()), 0.0)))

        # C. Distributional distances to nearest training context control pool
        rng = np.random.default_rng(self.seed + len(X_arr))
        sub_n = min(len(X_arr), self.mmd_max_cells)
        idx = rng.choice(len(X_arr), size=sub_n, replace=False) if len(X_arr) > sub_n else np.arange(len(X_arr))
        z50_sub = ((X_arr[idx] - self.pca_mean) @ self.basis_50).astype(np.float32)
        d_dist_mmd = _rbf_mmd2_unbiased(z50_sub, self.train_z50_subs[nn_idx], sigma=self.mmd_sigma)

        z20_sub = z50_sub[:, : self.basis_20.shape[1]]
        mu20 = z20_sub.mean(axis=0).astype(np.float64)
        cov20 = np.cov(z20_sub, rowvar=False) if len(z20_sub) > 2 else np.eye(z20_sub.shape[1]) * 1e-3
        if cov20.ndim == 0:
            cov20 = np.array([[float(cov20)]])
        d_dist_w2 = _gaussian_bures_w2(mu20, cov20, self.train_z20_means[nn_idx], self.train_z20_covs[nn_idx])
        d_dist_cov_frob = float(np.linalg.norm(cov20 - self.train_z20_covs[nn_idx], ord="fro"))

        return {
            "d_scgpt_cell_mean": d_scgpt_cell_mean,
            "d_scgpt_cell_med": d_scgpt_cell_med,
            "d_scgpt_centroid": d_scgpt_centroid,
            "d_scgpt_knn3": d_scgpt_knn3,
            "d_scgpt_knn5": d_scgpt_knn5,
            "scgpt_local_density": scgpt_density,
            "d_scgpt_neg_log_density": d_scgpt_neg_log_density,
            "alpha_orig_tau25": alpha_orig_25,
            "d_expr_gene_cos": d_expr_gene_cos,
            "d_expr_pca50_cos": d_expr_pca50_cos,
            "d_expr_pca50_l2": d_expr_pca50_l2,
            "d_expr_pca128_cos": d_expr_pca128_cos,
            "d_expr_pca128_cos_knn3": d_expr_pca128_cos_knn3,
            "d_expr_pca128_l2": d_expr_pca128_l2,
            "d_expr_pca128_std_l2": d_expr_pca128_std_l2,
            "d_expr_pca50_mahal": d_expr_pca50_mahal,
            "d_dist_mmd_pca50": d_dist_mmd,
            "d_dist_w2_pca20": d_dist_w2,
            "d_dist_cov_frob_pca20": d_dist_cov_frob,
        }

    def extract_drug_features(self, drug_name: str, dose: float) -> Dict[str, float]:
        """Compute leak-free drug reliability features, with structural k-NN fallback for unseen drugs."""
        is_seen = drug_name in self.seen_drug_names and drug_name in self.drug_train_stats
        d_idx = self.d2i.get(drug_name, None)

        d_tan = 0.0
        d_rk = 0.0
        tan_vec = None
        if d_idx is not None and self.tanimoto_to_train is not None:
            tan_vec = self.tanimoto_to_train[d_idx]
            d_tan = float(max(0.0, 1.0 - float(tan_vec.max())))
        if d_idx is not None and self.rdkit_cos_to_train is not None:
            rk_vec = self.rdkit_cos_to_train[d_idx]
            d_rk = float(max(0.0, 1.0 - float(rk_vec.max())))

        if is_seen:
            st = dict(self.drug_train_stats[drug_name])
        elif tan_vec is not None and len(self.train_drug_stat_order) > 0:
            # Unseen drug: Tanimoto-weighted k-NN over training drug reliability statistics (zero leakage!)
            k = min(self.unseen_drug_knn, len(tan_vec))
            top_idx = np.argsort(-tan_vec)[:k]
            w = np.maximum(tan_vec[top_idx].astype(np.float64), 1e-4)
            w = w / w.sum()
            st = {}
            for key in self.global_drug_fallback:
                vals = [self.drug_train_stats.get(self.train_drug_stat_order[j], self.global_drug_fallback)[key] for j in top_idx]
                st[key] = float(np.dot(w, vals))
            st["drug_n_train_ctx"] = 0.0
        else:
            st = dict(self.global_drug_fallback)

        st["drug_is_seen"] = 1.0 if is_seen else 0.0
        st["drug_tanimoto_min_dist"] = d_tan
        st["drug_rdkit_min_dist"] = d_rk
        st["log_dose"] = float(np.log1p(max(float(dose), 0.0)))
        return st

    def extract_prediction_features(
        self,
        delta_shared: np.ndarray,
        delta_ungated: np.ndarray,
        r_hat: Optional[np.ndarray] = None,
        seed_r_hats: Optional[Sequence[np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Compute inference-time observable prediction-dependent features (NO test DEGs!)."""
        ds = np.asarray(delta_shared, dtype=np.float64)
        du = np.asarray(delta_ungated, dtype=np.float64)
        rh = (du - ds) if r_hat is None else np.asarray(r_hat, dtype=np.float64)
        G = max(len(ds), 1)
        idx500 = self.train_top500_idx
        G5 = max(len(idx500), 1)

        sh_norm = float(np.linalg.norm(ds) / np.sqrt(G))
        ug_norm = float(np.linalg.norm(du) / np.sqrt(G))
        rh_norm = float(np.linalg.norm(rh) / np.sqrt(G))
        sh_norm_500 = float(np.linalg.norm(ds[idx500]) / np.sqrt(G5))
        rh_norm_500 = float(np.linalg.norm(rh[idx500]) / np.sqrt(G5))
        rel_proxy = float(rh_norm / (sh_norm + 1e-6))
        rel_proxy_500 = float(rh_norm_500 / (sh_norm_500 + 1e-6))

        denom = float(np.linalg.norm(ds) * np.linalg.norm(rh))
        cos_sh_rh = float(np.dot(ds, rh) / denom) if denom > 1e-12 else 0.0
        denom5 = float(np.linalg.norm(ds[idx500]) * np.linalg.norm(rh[idx500]))
        cos_sh_rh_500 = float(np.dot(ds[idx500], rh[idx500]) / denom5) if denom5 > 1e-12 else 0.0

        out = {
            "pred_r_hat_norm": rh_norm,
            "pred_r_hat_norm_top500": rh_norm_500,
            "pred_shared_norm": sh_norm,
            "pred_shared_norm_top500": sh_norm_500,
            "pred_ungated_norm": ug_norm,
            "pred_rel_mag_proxy": rel_proxy,
            "pred_rel_mag_proxy_top500": rel_proxy_500,
            "pred_cos_shared_rhat": cos_sh_rh,
            "pred_cos_shared_rhat_top500": cos_sh_rh_500,
        }
        if seed_r_hats is not None and len(seed_r_hats) >= 2:
            stack = np.stack([np.asarray(x, dtype=np.float64) for x in seed_r_hats], axis=0)  # [S, G]
            var_all = np.var(stack, axis=0)
            out["pred_seed_var_all"] = float(np.mean(var_all))
            out["pred_seed_var_top500"] = float(np.mean(var_all[idx500]))
            # Mean pairwise cosine disagreement (1 - cos)
            norms = np.linalg.norm(stack, axis=1, keepdims=True)
            unit = np.where(norms > 1e-12, stack / np.maximum(norms, 1e-12), 0.0)
            S = len(stack)
            cmat = unit @ unit.T
            off = (np.sum(cmat) - S) / max(S * (S - 1), 1)
            out["pred_seed_disagreement"] = float(np.clip(1.0 - off, 0.0, 2.0))
        return out
