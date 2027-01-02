"""Out-of-Context Conditional Reliability Calibration models (A0-A6) and risk objectives.

Theoretical foundation (Conditional Risk Minimization):
    alpha*(z) = argmin_{alpha in [0,1]} E[||r - alpha * r_hat||^2 | z]
              = clip( E[<r_hat, r> | z] / E[||r_hat||^2 | z], 0, 1 )

For linear output-space shrinkage, the exact per-group MSE risk depends strictly on three
sufficient statistics (e_rr, e_hh, e_hr):
    MSE(alpha_i) = e_rr[i] - 2 * alpha_i * e_hr[i] + alpha_i^2 * e_hh[i]

All distance weights are strictly constrained >= 0 (via softplus) and all distance inputs are
scaled strictly by non-negative calibration-set scales so that larger distance NEVER increases
predicted reliability alpha (exact distance monotonicity).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Leak-Free Calibration Feature Scaling
# =============================================================================

@dataclass
class CalibrationScaler:
    """Fits strictly on calibration (inner OOC) data.

    - `dist_cols`: scaled ONLY by non-negative scale (median/std) with lower clamp 0.0, so
      scaled distances remain strictly >= 0 and preserve exact monotonicity in exp(-lambda * D).
    - `other_cols`: standard z-score clipped to [-5, 5].
    """

    dist_cols: List[str] = field(default_factory=list)
    other_cols: List[str] = field(default_factory=list)
    dist_scale: Dict[str, float] = field(default_factory=dict)
    other_mean: Dict[str, float] = field(default_factory=dict)
    other_std: Dict[str, float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "CalibrationScaler":
        for c in self.dist_cols:
            vals = np.maximum(np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0), 0.0)
            # Use std if non-degenerate, else median/mean, else 1.0
            sc = float(np.std(vals))
            if sc < 1e-6:
                sc = float(np.mean(vals))
            if sc < 1e-6:
                sc = 1.0
            self.dist_scale[c] = sc
        for c in self.other_cols:
            vals = np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0)
            m = float(np.mean(vals))
            s = float(np.std(vals))
            self.other_mean[c] = m
            self.other_std[c] = s if s > 1e-6 else 1.0
        return self

    def transform_dist(self, df: pd.DataFrame, cols: Optional[Sequence[str]] = None) -> np.ndarray:
        use = list(cols) if cols is not None else self.dist_cols
        if not use:
            return np.zeros((len(df), 0), dtype=np.float32)
        arrs = []
        for c in use:
            v = np.maximum(np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0), 0.0)
            arrs.append(v / max(self.dist_scale.get(c, 1.0), 1e-8))
        return np.stack(arrs, axis=1).astype(np.float32)

    def transform_other(self, df: pd.DataFrame, cols: Optional[Sequence[str]] = None) -> np.ndarray:
        use = list(cols) if cols is not None else self.other_cols
        if not use:
            return np.zeros((len(df), 0), dtype=np.float32)
        arrs = []
        for c in use:
            v = np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0)
            z = (v - self.other_mean.get(c, 0.0)) / max(self.other_std.get(c, 1.0), 1e-8)
            arrs.append(np.clip(z, -5.0, 5.0))
        return np.stack(arrs, axis=1).astype(np.float32)

    def state_dict(self) -> Dict:
        return {
            "dist_cols": list(self.dist_cols),
            "other_cols": list(self.other_cols),
            "dist_scale": dict(self.dist_scale),
            "other_mean": dict(self.other_mean),
            "other_std": dict(self.other_std),
        }

    @classmethod
    def from_state_dict(cls, d: Dict) -> "CalibrationScaler":
        return cls(
            dist_cols=list(d["dist_cols"]),
            other_cols=list(d["other_cols"]),
            dist_scale=dict(d["dist_scale"]),
            other_mean=dict(d["other_mean"]),
            other_std=dict(d["other_std"]),
        )


# =============================================================================
# 2. Calibration Loss Functions (Section 8)
# =============================================================================

def calibration_loss(
    alpha: torch.Tensor,
    e_rr: torch.Tensor,
    e_hh: torch.Tensor,
    e_hr: torch.Tensor,
    loss_type: str = "direct_risk",
    eps: float = 1e-8,
    internal_grid_alphas: Optional[torch.Tensor] = None,
    internal_grid_mses: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact calibration objective over [N] groups.

    Supported `loss_type`:
      1. `direct_risk`: mean(e_rr - 2*alpha*e_hr + alpha^2*e_hh)
      2. `oracle_regression`: mean((alpha - alpha_oracle)^2)
      3. `energy_weighted_regression`: sum(e_hh * (alpha - alpha_oracle)^2) / sum(e_hh)
      4. `normalized_excess_risk`: mean((alpha^2*e_hh - 2*alpha*e_hr) / (e_rr + eps))
      5. `internal_spline_risk`: differentiable piecewise-linear interpolation of exact Version-II FiLM MSE
    """
    a = alpha.reshape(-1)
    if loss_type == "direct_risk":
        mse = e_rr - 2.0 * a * e_hr + (a * a) * e_hh
        return mse.mean()
    elif loss_type == "oracle_regression":
        a_orc = torch.where(e_hh > eps, (e_hr / (e_hh + eps)).clamp(0.0, 1.0), torch.zeros_like(e_hh))
        return ((a - a_orc) ** 2).mean()
    elif loss_type == "energy_weighted_regression":
        a_orc = torch.where(e_hh > eps, (e_hr / (e_hh + eps)).clamp(0.0, 1.0), torch.zeros_like(e_hh))
        return (e_hh * (a - a_orc) ** 2).sum() / (e_hh.sum() + eps)
    elif loss_type == "normalized_excess_risk":
        return (((a * a) * e_hh - 2.0 * a * e_hr) / (e_rr + 1e-4)).mean()
    elif loss_type == "internal_spline_risk":
        assert internal_grid_alphas is not None and internal_grid_mses is not None
        # Differentiable piecewise-linear interpolation over uniform grid [0, ..., 1] of K nodes
        K = internal_grid_alphas.numel()
        pos = a.clamp(0.0, 1.0) * (K - 1)
        idx0 = torch.floor(pos).long().clamp(0, K - 2)
        idx1 = idx0 + 1
        frac = pos - idx0.to(pos.dtype)
        row_idx = torch.arange(a.shape[0], device=a.device)
        m0 = internal_grid_mses[row_idx, idx0]
        m1 = internal_grid_mses[row_idx, idx1]
        return ((1.0 - frac) * m0 + frac * m1).mean()
    else:
        raise ValueError(f"Unknown loss_type={loss_type!r}")


# =============================================================================
# 3. Reliability Gate Hierarchy A0 - A6 (Section 7)
# =============================================================================

class BaseReliabilityGate(nn.Module):
    """Common interface for all reliability gates (A0 - A6)."""

    gate_name: str = "base"

    def forward(self, d_mat: torch.Tensor, x_mat: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def penalty(self) -> torch.Tensor:
        return torch.tensor(0.0, device=next(self.parameters()).device) if list(self.parameters()) else torch.tensor(0.0)

    def num_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def describe_params(self) -> Dict[str, float]:
        return {}


class GlobalShrinkageGate(BaseReliabilityGate):
    """A1: Learned Global Shrinkage  alpha = sigmoid(b)."""

    gate_name = "A1_global"

    def __init__(self, init_alpha: float = 0.5):
        super().__init__()
        a0 = float(np.clip(init_alpha, 1e-4, 1.0 - 1e-4))
        self.bias = nn.Parameter(torch.tensor(float(np.log(a0 / (1.0 - a0))), dtype=torch.float32))

    def forward(self, d_mat: torch.Tensor, x_mat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.bias).expand(d_mat.shape[0])

    def describe_params(self) -> Dict[str, float]:
        return {"bias": float(self.bias.item()), "alpha_global": float(torch.sigmoid(self.bias).item())}


class MonotoneLinearDistanceGate(BaseReliabilityGate):
    """A2 (single dist), A3 (dual dist), and A4 (drug/pred-aware) monotone logistic gate.

        alpha(z) = sigmoid(b - sum_j softplus(u_j) * D_j + w_other^T z_other)

    Guarantees partial derivative d(alpha)/d(D_j) <= 0 for every distance coordinate j.
    """

    def __init__(
        self,
        n_dist: int,
        n_other: int = 0,
        init_alpha: float = 0.5,
        name: str = "A3_dual_distance",
        dist_names: Optional[Sequence[str]] = None,
        other_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.gate_name = name
        self.n_dist = int(n_dist)
        self.n_other = int(n_other)
        self.dist_names = list(dist_names) if dist_names else [f"d{i}" for i in range(n_dist)]
        self.other_names = list(other_names) if other_names else [f"x{i}" for i in range(n_other)]

        a0 = float(np.clip(init_alpha, 1e-4, 1.0 - 1e-4))
        self.bias = nn.Parameter(torch.tensor(float(np.log(a0 / (1.0 - a0))), dtype=torch.float32))
        self.raw_w_dist = nn.Parameter(torch.full((self.n_dist,), -1.5, dtype=torch.float32)) if self.n_dist > 0 else None
        self.w_other = nn.Parameter(torch.zeros((self.n_other,), dtype=torch.float32)) if self.n_other > 0 else None

    def w_dist(self) -> torch.Tensor:
        if self.raw_w_dist is None:
            return torch.zeros((0,), device=self.bias.device, dtype=self.bias.dtype)
        return F.softplus(self.raw_w_dist)

    def forward(self, d_mat: torch.Tensor, x_mat: torch.Tensor) -> torch.Tensor:
        logit = self.bias.expand(d_mat.shape[0])
        if self.n_dist > 0:
            logit = logit - (d_mat[:, : self.n_dist] * self.w_dist().unsqueeze(0)).sum(dim=1)
        if self.n_other > 0:
            logit = logit + (x_mat[:, : self.n_other] * self.w_other.unsqueeze(0)).sum(dim=1)
        return torch.sigmoid(logit)

    def penalty(self) -> torch.Tensor:
        p = torch.tensor(0.0, device=self.bias.device, dtype=self.bias.dtype)
        if self.raw_w_dist is not None:
            p = p + (self.w_dist() ** 2).sum()
        if self.w_other is not None:
            p = p + (self.w_other ** 2).sum()
        return p

    def describe_params(self) -> Dict[str, float]:
        out = {"bias": float(self.bias.item())}
        if self.raw_w_dist is not None:
            wd = self.w_dist().detach().cpu().numpy()
            for nm, val in zip(self.dist_names, wd):
                out[f"w_dist_{nm}"] = float(val)
        if self.w_other is not None:
            wo = self.w_other.detach().cpu().numpy()
            for nm, val in zip(self.other_names, wo):
                out[f"w_other_{nm}"] = float(val)
        return out


class FactorizedReliabilityGate(BaseReliabilityGate):
    """A5: Factorized Reliability Gate separating base drug reliability from transfer decay.

        alpha_{c,d} = alpha_base(z_d, z_pred) * alpha_transfer(c, z_d)
        alpha_base  = sigmoid(b_base + w_base^T z_other)
        alpha_transfer = exp( - sum_j lambda_j(z_drug) * D_j(c) )
        lambda_j(z_drug) = softplus(a_j + u_j^T z_drug) >= 0

    Since D_j(c) >= 0 and lambda_j >= 0, alpha_transfer in (0, 1] and alpha_{c,d} in (0, 1),
    strictly non-increasing in every distance coordinate D_j.
    """

    gate_name = "A5_factorized"

    def __init__(
        self,
        n_dist: int,
        n_other: int,
        n_drug_mod: Optional[int] = None,
        init_alpha: float = 0.55,
        dist_names: Optional[Sequence[str]] = None,
        other_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.n_dist = int(n_dist)
        self.n_other = int(n_other)
        self.n_drug_mod = int(n_other if n_drug_mod is None else n_drug_mod)
        self.dist_names = list(dist_names) if dist_names else [f"d{i}" for i in range(n_dist)]
        self.other_names = list(other_names) if other_names else [f"x{i}" for i in range(n_other)]

        a0 = float(np.clip(init_alpha, 1e-3, 0.999))
        self.b_base = nn.Parameter(torch.tensor(float(np.log(a0 / (1.0 - a0))), dtype=torch.float32))
        self.w_base = nn.Parameter(torch.zeros((self.n_other,), dtype=torch.float32)) if self.n_other > 0 else None
        self.lam_bias = nn.Parameter(torch.full((self.n_dist,), -2.0, dtype=torch.float32))
        self.lam_mod = (
            nn.Parameter(torch.zeros((self.n_dist, self.n_drug_mod), dtype=torch.float32))
            if self.n_drug_mod > 0
            else None
        )

    def forward_factors(self, d_mat: torch.Tensor, x_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_pos = d_mat[:, : self.n_dist].clamp(min=0.0)
        logit_base = self.b_base.expand(d_pos.shape[0])
        if self.w_base is not None:
            logit_base = logit_base + (x_mat[:, : self.n_other] * self.w_base.unsqueeze(0)).sum(dim=1)
        alpha_base = torch.sigmoid(logit_base)

        lam_raw = self.lam_bias.unsqueeze(0).expand(d_pos.shape[0], -1)
        if self.lam_mod is not None:
            lam_raw = lam_raw + x_mat[:, : self.n_drug_mod] @ self.lam_mod.T
        lam = F.softplus(lam_raw)  # [N, n_dist] >= 0
        decay = (lam * d_pos).sum(dim=1).clamp(max=30.0)
        alpha_transfer = torch.exp(-decay)
        return alpha_base * alpha_transfer, alpha_base, alpha_transfer

    def forward(self, d_mat: torch.Tensor, x_mat: torch.Tensor) -> torch.Tensor:
        alpha, _, _ = self.forward_factors(d_mat, x_mat)
        return alpha

    def penalty(self) -> torch.Tensor:
        p = (F.softplus(self.lam_bias) ** 2).sum()
        if self.w_base is not None:
            p = p + (self.w_base ** 2).sum()
        if self.lam_mod is not None:
            p = p + 2.0 * (self.lam_mod ** 2).sum()
        return p

    def describe_params(self) -> Dict[str, float]:
        out = {
            "b_base": float(self.b_base.item()),
            "alpha_base_at_zero": float(torch.sigmoid(self.b_base).item()),
        }
        lb = F.softplus(self.lam_bias).detach().cpu().numpy()
        for nm, val in zip(self.dist_names, lb):
            out[f"lambda0_{nm}"] = float(val)
        return out


class LightweightMonotoneNonlinearGate(BaseReliabilityGate):
    """A6: Small partially monotone residual MLP calibrator (explicitly parameter-budgeted).

    Combines a monotone linear distance branch with a tiny 1-hidden-layer residual network whose
    distance-input weights and output weights are constrained non-negative (softplus) through
    monotone tanh activations so d(alpha)/d(D_j) <= 0 holds everywhere!
    """

    gate_name = "A6_nonlinear_monotone"

    def __init__(self, n_dist: int, n_other: int, hidden_dim: int = 12, init_alpha: float = 0.5):
        super().__init__()
        self.n_dist = int(n_dist)
        self.n_other = int(n_other)
        self.hidden_dim = int(hidden_dim)

        a0 = float(np.clip(init_alpha, 1e-4, 1.0 - 1e-4))
        self.bias = nn.Parameter(torch.tensor(float(np.log(a0 / (1.0 - a0))), dtype=torch.float32))
        self.raw_w_lin_d = nn.Parameter(torch.full((self.n_dist,), -1.5, dtype=torch.float32))
        self.w_lin_x = nn.Parameter(torch.zeros((self.n_other,), dtype=torch.float32)) if self.n_other > 0 else None

        # Monotone hidden branch: h = tanh(-W_d^+ D + W_x x + b_h), out = v^+ . h
        # Since d(h)/d(D) <= 0 and v^+ >= 0, d(out)/d(D) <= 0 everywhere!
        self.raw_W_d = nn.Parameter(torch.full((self.hidden_dim, self.n_dist), -2.5, dtype=torch.float32))
        self.W_x = (
            nn.Parameter(torch.randn((self.hidden_dim, self.n_other), dtype=torch.float32) * 0.05)
            if self.n_other > 0
            else None
        )
        self.b_h = nn.Parameter(torch.zeros((self.hidden_dim,), dtype=torch.float32))
        self.raw_v = nn.Parameter(torch.full((self.hidden_dim,), -2.5, dtype=torch.float32))

    def forward(self, d_mat: torch.Tensor, x_mat: torch.Tensor) -> torch.Tensor:
        d = d_mat[:, : self.n_dist]
        logit = self.bias - (d * F.softplus(self.raw_w_lin_d).unsqueeze(0)).sum(dim=1)
        if self.w_lin_x is not None:
            logit = logit + (x_mat[:, : self.n_other] * self.w_lin_x.unsqueeze(0)).sum(dim=1)
        h_in = -d @ F.softplus(self.raw_W_d).T + self.b_h.unsqueeze(0)
        if self.W_x is not None:
            h_in = h_in + x_mat[:, : self.n_other] @ self.W_x.T
        h = torch.tanh(h_in)
        logit = logit + (h * F.softplus(self.raw_v).unsqueeze(0)).sum(dim=1)
        return torch.sigmoid(logit)

    def penalty(self) -> torch.Tensor:
        p = (F.softplus(self.raw_w_lin_d) ** 2).sum() + (F.softplus(self.raw_W_d) ** 2).sum() + (F.softplus(self.raw_v) ** 2).sum()
        if self.w_lin_x is not None:
            p = p + (self.w_lin_x ** 2).sum()
        if self.W_x is not None:
            p = p + (self.W_x ** 2).sum()
        return p


# =============================================================================
# 4. Deterministic Calibrator Fitting + Inner-CV Regularization Selection
# =============================================================================

@dataclass
class CalibratedPredictor:
    """Bundled scaler + fitted gate model with exact column provenance."""

    gate: BaseReliabilityGate
    scaler: CalibrationScaler
    dist_cols: List[str]
    other_cols: List[str]
    loss_type: str
    l2_reg: float
    train_loss: float
    meta: Dict = field(default_factory=dict)

    @torch.no_grad()
    def predict_alpha(self, df: pd.DataFrame) -> np.ndarray:
        self.gate.eval()
        d_np = self.scaler.transform_dist(df, self.dist_cols)
        x_np = self.scaler.transform_other(df, self.other_cols)
        dev = next(self.gate.parameters()).device if list(self.gate.parameters()) else torch.device("cpu")
        d_t = torch.from_numpy(d_np).to(dev)
        x_t = torch.from_numpy(x_np).to(dev)
        a = self.gate(d_t, x_t).detach().cpu().numpy().astype(np.float64)
        return np.clip(a, 0.0, 1.0)


def fit_reliability_gate(
    gate_cls_fn,
    df_cal: pd.DataFrame,
    dist_cols: Sequence[str],
    other_cols: Sequence[str],
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    loss_type: str = "direct_risk",
    l2_reg: float = 1e-4,
    max_steps: int = 300,
    lbfgs_max_iter: int = 80,
    lr: float = 0.05,
    seed: int = 1327,
    internal_grid_alphas: Optional[np.ndarray] = None,
    internal_grid_mses: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
) -> CalibratedPredictor:
    """Deterministically fit a reliability gate strictly on calibration data."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    d_cols = list(dist_cols)
    o_cols = list(other_cols)
    scaler = CalibrationScaler(dist_cols=d_cols, other_cols=o_cols).fit(df_cal)
    d_t = torch.from_numpy(scaler.transform_dist(df_cal, d_cols))
    x_t = torch.from_numpy(scaler.transform_other(df_cal, o_cols))
    rr_t = torch.from_numpy(np.asarray(e_rr, dtype=np.float32))
    hh_t = torch.from_numpy(np.asarray(e_hh, dtype=np.float32))
    hr_t = torch.from_numpy(np.asarray(e_hr, dtype=np.float32))
    sw_t = (
        torch.from_numpy(np.asarray(sample_weights, dtype=np.float32))
        if sample_weights is not None
        else None
    )

    ig_a = torch.from_numpy(np.asarray(internal_grid_alphas, dtype=np.float32)) if internal_grid_alphas is not None else None
    ig_m = torch.from_numpy(np.asarray(internal_grid_mses, dtype=np.float32)) if internal_grid_mses is not None else None

    # Closed-form global init for warm start
    denom = float(np.sum(e_hh))
    a_init = float(np.clip(np.sum(e_hr) / denom, 0.05, 0.95)) if denom > 1e-12 else 0.5

    gate: BaseReliabilityGate = gate_cls_fn(a_init)
    gate.train()

    risk_scale = float(torch.mean(rr_t).item()) if loss_type in ("direct_risk", "internal_spline_risk") else 1.0
    reg_coeff = l2_reg * max(risk_scale, 1e-4)

    def _loss_fn() -> torch.Tensor:
        a = gate(d_t, x_t)
        if sw_t is not None and loss_type == "direct_risk":
            mse = rr_t - 2.0 * a * hr_t + (a * a) * hh_t
            base = (mse * sw_t).sum() / (sw_t.sum() + 1e-8)
        else:
            base = calibration_loss(
                a, rr_t, hh_t, hr_t,
                loss_type=loss_type,
                internal_grid_alphas=ig_a,
                internal_grid_mses=ig_m,
            )
        return base + reg_coeff * gate.penalty()

    # Phase 1: Adam warm-up for robust basin finding
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    for _ in range(max_steps):
        opt.zero_grad()
        loss = _loss_fn()
        loss.backward()
        opt.step()

    # Phase 2: L-BFGS polish to machine precision on smooth convex/quasi-convex objectives
    if lbfgs_max_iter > 0:
        lbfgs = torch.optim.LBFGS(gate.parameters(), lr=0.5, max_iter=lbfgs_max_iter, line_search_fn="strong_wolfe")

        def _closure():
            lbfgs.zero_grad()
            l = _loss_fn()
            l.backward()
            return l

        try:
            lbfgs.step(_closure)
        except Exception:
            pass

    gate.eval()
    with torch.no_grad():
        final_loss = float(_loss_fn().item())

    return CalibratedPredictor(
        gate=gate,
        scaler=scaler,
        dist_cols=d_cols,
        other_cols=o_cols,
        loss_type=loss_type,
        l2_reg=float(l2_reg),
        train_loss=final_loss,
        meta={"n_cal_groups": int(len(df_cal)), "n_params": gate.num_learnable_params(), "params": gate.describe_params()},
    )


def select_l2_via_inner_cv(
    gate_cls_fn,
    df_cal: pd.DataFrame,
    dist_cols: Sequence[str],
    other_cols: Sequence[str],
    e_rr: np.ndarray,
    e_hh: np.ndarray,
    e_hr: np.ndarray,
    cv_group_col: str,
    l2_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 5e-2, 2e-1),
    loss_type: str = "direct_risk",
    seed: int = 1327,
    internal_grid_alphas: Optional[np.ndarray] = None,
    internal_grid_mses: Optional[np.ndarray] = None,
) -> Tuple[CalibratedPredictor, float, Dict[float, float]]:
    """Select L2 penalty strictly by group-CV inside the calibration set (zero test leakage!),
    then refit on the full calibration set using the selected L2."""
    groups = df_cal[cv_group_col].astype(str).to_numpy()
    uniq_g = sorted(np.unique(groups).tolist())
    if len(uniq_g) < 2 or len(l2_grid) == 1:
        best_l2 = float(l2_grid[0])
        pred = fit_reliability_gate(
            gate_cls_fn, df_cal, dist_cols, other_cols, e_rr, e_hh, e_hr,
            loss_type=loss_type, l2_reg=best_l2, seed=seed,
            internal_grid_alphas=internal_grid_alphas, internal_grid_mses=internal_grid_mses,
        )
        return pred, best_l2, {best_l2: pred.train_loss}

    cv_scores: Dict[float, float] = {}
    for l2 in l2_grid:
        val_mses = []
        for ug in uniq_g:
            val_m = groups == ug
            tr_m = ~val_m
            if tr_m.sum() < 5 or val_m.sum() < 1:
                continue
            p = fit_reliability_gate(
                gate_cls_fn,
                df_cal.loc[tr_m].reset_index(drop=True),
                dist_cols,
                other_cols,
                e_rr[tr_m],
                e_hh[tr_m],
                e_hr[tr_m],
                loss_type=loss_type,
                l2_reg=float(l2),
                max_steps=60,
                lbfgs_max_iter=35,
                seed=seed,
                internal_grid_alphas=internal_grid_alphas,
                internal_grid_mses=internal_grid_mses[tr_m] if internal_grid_mses is not None else None,
            )
            a_val = p.predict_alpha(df_cal.loc[val_m].reset_index(drop=True))
            if loss_type == "internal_spline_risk" and internal_grid_alphas is not None and internal_grid_mses is not None:
                K = len(internal_grid_alphas)
                pos = np.clip(a_val, 0.0, 1.0) * (K - 1)
                i0 = np.clip(np.floor(pos).astype(int), 0, K - 2)
                fr = pos - i0
                gm = internal_grid_mses[val_m]
                row_i = np.arange(len(a_val))
                vm = (1.0 - fr) * gm[row_i, i0] + fr * gm[row_i, i0 + 1]
            else:
                vm = np.maximum(e_rr[val_m] - 2.0 * a_val * e_hr[val_m] + (a_val ** 2) * e_hh[val_m], 0.0)
            val_mses.append(float(np.mean(vm)))
        cv_scores[float(l2)] = float(np.mean(val_mses)) if val_mses else float("inf")

    best_l2 = min(cv_scores, key=lambda k: cv_scores[k])
    final_pred = fit_reliability_gate(
        gate_cls_fn, df_cal, dist_cols, other_cols, e_rr, e_hh, e_hr,
        loss_type=loss_type, l2_reg=best_l2, seed=seed,
        internal_grid_alphas=internal_grid_alphas, internal_grid_mses=internal_grid_mses,
    )
    final_pred.meta["inner_cv_scores"] = cv_scores
    return final_pred, best_l2, cv_scores


def build_gate_factory(
    arch: str,
    dist_cols: Sequence[str],
    other_cols: Sequence[str],
    n_drug_mod: Optional[int] = None,
):
    """Factory returning a callable `fn(init_alpha) -> BaseReliabilityGate` for A1..A6."""
    n_d = len(dist_cols)
    n_o = len(other_cols)
    if arch == "A1_global":
        return lambda a0: GlobalShrinkageGate(init_alpha=a0)
    if arch in ("A2_single_scgpt", "A2_single_expr", "A2_single_dist", "A3_dual_distance", "A4_drug_aware"):
        return lambda a0: MonotoneLinearDistanceGate(
            n_dist=n_d, n_other=n_o, init_alpha=a0, name=arch,
            dist_names=dist_cols, other_names=other_cols,
        )
    if arch == "A5_factorized":
        return lambda a0: FactorizedReliabilityGate(
            n_dist=n_d, n_other=n_o, n_drug_mod=n_drug_mod, init_alpha=a0,
            dist_names=dist_cols, other_names=other_cols,
        )
    if arch == "A6_nonlinear_monotone":
        return lambda a0: LightweightMonotoneNonlinearGate(
            n_dist=n_d, n_other=n_o, hidden_dim=12, init_alpha=a0,
        )
    raise ValueError(f"Unknown gate architecture: {arch!r}")
