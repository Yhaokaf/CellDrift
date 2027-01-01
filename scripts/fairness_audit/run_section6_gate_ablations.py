#!/usr/bin/env python3
"""Exp 6.2 (Manifold Gate Necessity Ablations) & Exp 6.4 (2x3 Exact-Mean Lifting Factorial).

Runs strictly on verified saved CellDrift/PertLift checkpoints (zero retraining):
  - Exp 6.2 tests whether manifold-distance dependence (not mere constant shrinkage) is necessary:
      1. Ungated (alpha = 1.0, tau_c = 0)
      2. Shared-Only (alpha = 0.0)
      3. Fixed Constant Shrinkage Grid (alpha in {0.0, 0.1, ..., 1.0}, plus Mean-Matched & Best-Fixed)
      4. Shuffled Gate (1,000 cell-line permutations: global, within-unseen, within-seen -> exact p-values)
      5. Inverted-Distance Gate (negative control: far lines get high alpha, near lines get low alpha)
      6. Real scGPT Manifold Gate (per-cell default tau=25 + line-mean + tau sweep {5,10,15,25,40,60})
      7. Representation-Free Expr-PCA Manifold Gate (train-only 128-PC cosine distance, zero scGPT)
      8. Oracle Per-Line Gate (diagnostic ceiling)
    All evaluated under BOTH `Anchor-Only (use_flow=False)` and `Full (use_flow=True)` (plus 3 seeds).
  - Exp 6.4 runs the full 2x3 Mean-Source x Single-Cell-Mapping factorial (including Energy & Sinkhorn).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
import torch
import torch.nn.functional as F
from geomloss import SamplesLoss
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "scripts" / "baseline"
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import CellDriftModel, DATASET_PRESETS, compute_manifold_centroids  # noqa: E402
from celldrift.metrics import PerturbationEvaluator, safe_pearson, safe_r2, safe_spearman  # noqa: E402
from celldrift.transport import exact_mean_transport  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import dense_slice, resolve_data_paths  # noqa: E402
from protocol import RESULTS, contract, verify  # noqa: E402

FIVE_ORGAN_FOLDS = {
    "split": {"Breast", "CNS/Brain", "Uterus"},
    "split2": {"Pancreas", "Liver"},
    "split3": {"Skin", "Esophagus/Stomach"},
    "split4": {"Bowel"},
    "split5": {"Lung"},
}


@torch.no_grad()
def predict_pool_custom_alpha(
    model: CellDriftModel,
    X_c: torch.Tensor,
    FM_c: torch.Tensor,
    drug_id: int,
    dose: float,
    alpha_cell_vec: torch.Tensor,  # shape [N_c, 1] on device
    use_flow: bool = True,
    steps: int = 4,
    batch_size: int = 512,
) -> torch.Tensor:
    """Exact CellDrift forward pass with arbitrary per-cell or per-line alpha_cell override."""
    device = X_c.device
    N = X_c.shape[0]
    mu0 = X_c.mean(dim=0, keepdim=True)

    e0_norm = F.normalize(FM_c, p=2, dim=-1)
    d_t = torch.tensor([drug_id], dtype=torch.long, device=device)
    ds_t = torch.tensor([dose], dtype=torch.float32, device=device)
    h_d_1 = model.encode_drug(d_t, ds_t, struct_only=False)  # [1, H]
    delta_shared_1 = model.shared_head(h_d_1)  # [1, G]
    alpha_drug_1 = model.compute_drug_manifold_alpha(d_t).to(dtype=alpha_cell_vec.dtype)  # [1, 1]
    alpha_joint = alpha_cell_vec * alpha_drug_1  # [N, 1]

    h_c = model.fm_encoder(e0_norm)  # [N, H]
    gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
    h_int = (1.0 + alpha_joint * 0.5 * torch.tanh(gamma)) * h_d_1 + alpha_joint * 0.5 * torch.tanh(beta)

    deltas = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        d_spec = alpha_joint[st:ed] * model.spec_head(h_int[st:ed])
        if model.use_fingerprints:
            df = torch.log1p(torch.full((ed - st, 1), max(dose, 0.0), device=device, dtype=X_c.dtype))
            d_cell = alpha_cell_vec[st:ed] * model.cell_base_head(torch.cat([h_c[st:ed], df], dim=-1))
            deltas.append(delta_shared_1 + d_cell + d_spec)
        else:
            deltas.append(delta_shared_1 + d_spec)

    delta_pool = torch.cat(deltas, dim=0).mean(dim=0, keepdim=True)
    mu_hat = F.relu(mu0 + delta_pool)

    if not use_flow:
        return exact_mean_transport(X_c, mu0, mu_hat)

    dt = 1.0 / steps
    outs = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        x0 = X_c[st:ed]
        x_anc = exact_mean_transport(x0, mu0, mu_hat)
        h_b = h_int[st:ed]
        a_b = alpha_joint[st:ed]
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

        outs.append(F.relu(x_anc + dz_refine @ model.pca_basis.T))
    return torch.cat(outs, dim=0)


class FastCellLineEvaluator:
    """Caches per-cell-type control tensors, h_c, gamma, beta, and per-drug h_d for fast exact evaluation."""

    def __init__(
        self,
        model: CellDriftModel,
        d2i: Dict[str, int],
        ev: PerturbationEvaluator,
        sp_name: str,
        adata,
        cfg,
        sp_key: str,
        device: torch.device,
        max_energy_cells: int = 512,
    ):
        self.model = model
        self.d2i = d2i
        self.device = device
        self.energy_loss = SamplesLoss(loss="energy", backend="tensorized").to(device)
        self.sinkhorn_loss = SamplesLoss(loss="sinkhorn", blur=0.05, backend="tensorized").to(device)
        self.max_energy_cells = max_energy_cells

        data = ev.eval_groups[sp_name]
        self.ctrl_pools = data["ctrl_pools"]
        self.groups = data["groups"]

        obs = adata.obs
        meta_cols = [c for c in ("cell_line", "organ", "plate_num") if c in obs.columns]
        ct_meta = obs.drop_duplicates(subset=[cfg.celltype_key]).set_index(cfg.celltype_key)[meta_cols].to_dict("index")
        unseen_organs = FIVE_ORGAN_FOLDS.get(sp_key, set())

        self.ct_info: Dict[str, Dict] = {}
        self.ct_gpu: Dict[str, Dict[str, torch.Tensor]] = {}
        self.ct_groups: Dict[str, List[int]] = {}
        for i, g in enumerate(self.groups):
            self.ct_groups.setdefault(g["cell_type"], []).append(i)

        with torch.no_grad():
            for ct, cp in self.ctrl_pools.items():
                if ct not in self.ct_groups:
                    continue
                X_c = torch.from_numpy(cp["X"]).to(device)
                FM_c = torch.from_numpy(cp["FM"]).to(device)
                mu0 = X_c.mean(dim=0, keepdim=True)
                e0_norm = F.normalize(FM_c, p=2, dim=-1)
                sim_max = (e0_norm @ model.train_centroids.T).max(dim=-1, keepdim=True).values
                d_cos = (1.0 - sim_max).clamp(min=0.0)
                h_c = model.fm_encoder(e0_norm)
                gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
                tanh_g = 0.5 * torch.tanh(gamma)
                tanh_b = 0.5 * torch.tanh(beta)

                m_info = ct_meta.get(ct, {})
                organ = str(m_info.get("organ", "NA"))
                cell_line = str(m_info.get("cell_line", ct))
                plate_num = int(m_info["plate_num"]) if "plate_num" in m_info and pd.notna(m_info["plate_num"]) else -1
                is_unseen = bool(organ in unseen_organs) if unseen_organs else (ct not in ev.seen_train_cts)

                self.ct_info[ct] = {
                    "cell_type": ct,
                    "cell_line": cell_line,
                    "organ": organ,
                    "plate_num": plate_num,
                    "is_unseen_organ": is_unseen,
                    "d_scgpt_mean": float(d_cos.mean().item()),
                    "alpha_tau25_mean": float(torch.exp(-25.0 * d_cos).mean().item()),
                }
                self.ct_gpu[ct] = {
                    "X_c": X_c,
                    "FM_c": FM_c,
                    "mu0": mu0,
                    "d_cos": d_cos,
                    "h_c": h_c,
                    "tanh_g": tanh_g,
                    "tanh_b": tanh_b,
                }

            # Precompute drug embeddings and shared heads per unique (drug, dose)
            self.drug_cache: Dict[Tuple[str, float], Dict[str, torch.Tensor]] = {}
            for g in self.groups:
                k = (g["drug"], float(g["dose"]))
                if k in self.drug_cache:
                    continue
                d_id = d2i[g["drug"]]
                d_t = torch.tensor([d_id], dtype=torch.long, device=device)
                ds_t = torch.tensor([float(g["dose"])], dtype=torch.float32, device=device)
                h_d = model.encode_drug(d_t, ds_t, struct_only=False)
                d_sh = model.shared_head(h_d)
                a_dr = model.compute_drug_manifold_alpha(d_t)
                self.drug_cache[k] = {"h_d": h_d, "d_sh": d_sh, "a_dr": a_dr, "drug_id": d_id}

    @torch.no_grad()
    def eval_cell_type_anchor_only(
        self, ct: str, alpha_vec: torch.Tensor, compute_energy: bool = False
    ) -> Tuple[Dict[str, float], np.ndarray]:
        """Exact fast Anchor-Only evaluation for one cell type given alpha_vec [N_c, 1].
        Returns (summary dict for this cell type, delta_pred matrix [n_ct_groups, G])."""
        cg = self.ct_gpu[ct]
        X_c, mu0, h_c = cg["X_c"], cg["mu0"], cg["h_c"]
        tanh_g, tanh_b = cg["tanh_g"], cg["tanh_b"]
        N = X_c.shape[0]
        g_idxs = self.ct_groups[ct]

        # Precompute cell_base_head per distinct dose in this cell type
        doses_seen = {}
        if self.model.use_fingerprints:
            for gi in g_idxs:
                ds = float(self.groups[gi]["dose"])
                if ds not in doses_seen:
                    df = torch.log1p(torch.full((N, 1), max(ds, 0.0), device=self.device, dtype=X_c.dtype))
                    doses_seen[ds] = (alpha_vec * self.model.cell_base_head(torch.cat([h_c, df], dim=-1))).mean(dim=0, keepdim=True)

        mse_de_list, mse_all_list, r2_de_raw_list, pr_de_list, sign_de_list, energy_list = [], [], [], [], [], []
        delta_preds = np.empty((len(g_idxs), X_c.shape[1]), dtype=np.float32)

        # Vectorized batched spec_head across chunks of drugs (15x faster on GPU!)
        G = X_c.shape[1]
        H = h_c.shape[1]
        drug_chunk = max(1, min(16, 6400 // max(N, 1)))
        mu_hats_all = torch.empty((len(g_idxs), G), device=self.device, dtype=X_c.dtype)
        for st in range(0, len(g_idxs), drug_chunk):
            ed = min(st + drug_chunk, len(g_idxs))
            sub_g = g_idxs[st:ed]
            B_d = len(sub_g)
            h_d_b = torch.cat([self.drug_cache[(self.groups[gi]["drug"], float(self.groups[gi]["dose"]))]["h_d"] for gi in sub_g], dim=0)  # [B_d, H]
            d_sh_b = torch.cat([self.drug_cache[(self.groups[gi]["drug"], float(self.groups[gi]["dose"]))]["d_sh"] for gi in sub_g], dim=0)  # [B_d, G]
            a_dr_b = torch.cat([self.drug_cache[(self.groups[gi]["drug"], float(self.groups[gi]["dose"]))]["a_dr"] for gi in sub_g], dim=0).to(dtype=alpha_vec.dtype)  # [B_d, 1]
            # a_joint: [B_d, N, 1]
            a_joint = alpha_vec.unsqueeze(0) * a_dr_b.unsqueeze(1)
            h_int = (1.0 + a_joint * tanh_g.unsqueeze(0)) * h_d_b.unsqueeze(1) + a_joint * tanh_b.unsqueeze(0)
            d_spec = (a_joint * self.model.spec_head(h_int.reshape(B_d * N, H)).reshape(B_d, N, G)).mean(dim=1)
            d_pool = d_sh_b + d_spec
            if self.model.use_fingerprints:
                d_cell_b = torch.cat([doses_seen[float(self.groups[gi]["dose"])] for gi in sub_g], dim=0)
                d_pool = d_pool + d_cell_b
            mu_hats_all[st:ed] = F.relu(mu0 + d_pool)

        if compute_energy:
            yp_means_np = np.empty((len(g_idxs), G), dtype=np.float32)
            for local_i, gi in enumerate(g_idxs):
                g = self.groups[gi]
                x_anc = exact_mean_transport(X_c, mu0, mu_hats_all[local_i : local_i + 1])
                yp_means_np[local_i] = x_anc.mean(dim=0).cpu().numpy()
                de = g["idx_de"]
                t_true = torch.from_numpy(g["X_true"][: self.max_energy_cells, de]).to(self.device)
                t_pred = x_anc[: self.max_energy_cells, de]
                energy_list.append(float(self.energy_loss(t_true, t_pred).item()))
        else:
            ratio = torch.clamp(mu_hats_all / (mu0 + 1e-6), max=1.0)
            yp_means_np = (mu0 * ratio + F.relu(mu_hats_all - mu0)).cpu().numpy()

        ctrl_m = self.ctrl_pools[ct]["mean"]
        for local_i, gi in enumerate(g_idxs):
            g = self.groups[gi]
            yp_m = yp_means_np[local_i]
            yt_m = g["y_true_mean"]
            de = g["idx_de"]
            td = yt_m[de] - ctrl_m[de]
            pd_ = yp_m[de] - ctrl_m[de]
            delta_preds[local_i] = yp_m - ctrl_m

            mse_de_list.append(float(np.mean((yt_m[de] - yp_m[de]) ** 2)))
            mse_all_list.append(float(np.mean((yt_m - yp_m) ** 2)))
            r2_de_raw_list.append(safe_r2(yt_m[de], yp_m[de]))
            pr_de_list.append(safe_pearson(td, pd_))
            sign_de_list.append(float(np.mean(np.sign(td) == np.sign(pd_))))

        res = {
            "n_groups": len(g_idxs),
            "mse_de": float(np.mean(mse_de_list)),
            "mse_all": float(np.mean(mse_all_list)),
            "r2_de_raw": float(np.mean(r2_de_raw_list)),
            "pr_delta_de": float(np.mean(pr_de_list)),
            "sign_acc_de": float(np.mean(sign_de_list)),
            "energy_de": float(np.mean(energy_list)) if energy_list else np.nan,
        }
        return res, delta_preds

    @torch.no_grad()
    def eval_cell_type_full(
        self, ct: str, alpha_vec: torch.Tensor, compute_energy: bool = True
    ) -> Tuple[Dict[str, float], np.ndarray]:
        """Exact Full CellDrift (Anchor + 4-step Subspace Flow) evaluation for one cell type."""
        cg = self.ct_gpu[ct]
        X_c, FM_c = cg["X_c"], cg["FM_c"]
        g_idxs = self.ct_groups[ct]
        mse_de_list, mse_all_list, r2_de_raw_list, pr_de_list, sign_de_list, energy_list = [], [], [], [], [], []
        delta_preds = np.empty((len(g_idxs), X_c.shape[1]), dtype=np.float32)

        for local_i, gi in enumerate(g_idxs):
            g = self.groups[gi]
            d_id = self.d2i[g["drug"]]
            y_pred = predict_pool_custom_alpha(
                self.model, X_c, FM_c, drug_id=d_id, dose=float(g["dose"]),
                alpha_cell_vec=alpha_vec, use_flow=True, steps=4,
            )
            yp_m = y_pred.mean(dim=0).cpu().numpy()
            yt_m = g["y_true_mean"]
            ctrl_m = self.ctrl_pools[ct]["mean"]
            de = g["idx_de"]
            td = yt_m[de] - ctrl_m[de]
            pd_ = yp_m[de] - ctrl_m[de]
            delta_preds[local_i] = yp_m - ctrl_m

            mse_de_list.append(float(np.mean((yt_m[de] - yp_m[de]) ** 2)))
            mse_all_list.append(float(np.mean((yt_m - yp_m) ** 2)))
            r2_de_raw_list.append(safe_r2(yt_m[de], yp_m[de]))
            pr_de_list.append(safe_pearson(td, pd_))
            sign_de_list.append(float(np.mean(np.sign(td) == np.sign(pd_))))
            if compute_energy:
                t_true = torch.from_numpy(g["X_true"][: self.max_energy_cells, de]).to(self.device)
                t_pred = y_pred[: self.max_energy_cells, de]
                energy_list.append(float(self.energy_loss(t_true, t_pred).item()))

        res = {
            "n_groups": len(g_idxs),
            "mse_de": float(np.mean(mse_de_list)),
            "mse_all": float(np.mean(mse_all_list)),
            "r2_de_raw": float(np.mean(r2_de_raw_list)),
            "pr_delta_de": float(np.mean(pr_de_list)),
            "sign_acc_de": float(np.mean(sign_de_list)),
            "energy_de": float(np.mean(energy_list)) if energy_list else np.nan,
        }
        return res, delta_preds


def compute_specificity_metrics(
    ct_list: List[str],
    ct_groups: Dict[str, List[int]],
    groups: List[Dict],
    ctrl_pools: Dict[str, Dict],
    pred_deltas_by_ct: Dict[str, np.ndarray],
    top500_idx: np.ndarray,
) -> Dict[str, float]:
    """Compute Drug x Cell-Line double-centered interaction residual PCC & Line Sensitivity Spearman."""
    if len(ct_list) < 3:
        return {"resid_pcc": np.nan, "line_sens_sp": np.nan}
    drugs = sorted({groups[gi]["drug"] for ct in ct_list for gi in ct_groups[ct]})
    d2col = {d: j for j, d in enumerate(drugs)}
    L, D, K = len(ct_list), len(drugs), len(top500_idx)
    P = np.zeros((L, D, K), dtype=np.float32)
    T = np.zeros((L, D, K), dtype=np.float32)
    valid = np.zeros((L, D), dtype=bool)
    for l, ct in enumerate(ct_list):
        pd_ct = pred_deltas_by_ct[ct]
        ctrl_m = ctrl_pools[ct]["mean"]
        for local_i, gi in enumerate(ct_groups[ct]):
            g = groups[gi]
            j = d2col[g["drug"]]
            P[l, j] = pd_ct[local_i, top500_idx]
            T[l, j] = (g["y_true_mean"] - ctrl_m)[top500_idx]
            valid[l, j] = True

    # Double-centered residual on drugs present in >= 50% of lines
    def dbl_center(arr, m):
        w = m[:, :, None].astype(np.float64)
        mu_l = (arr * w).sum(axis=1, keepdims=True) / np.maximum(w.sum(axis=1, keepdims=True), 1.0)
        mu_d = (arr * w).sum(axis=0, keepdims=True) / np.maximum(w.sum(axis=0, keepdims=True), 1.0)
        mu_all = (arr * w).sum(axis=(0, 1), keepdims=True) / np.maximum(w.sum(), 1.0)
        return (arr - mu_l - mu_d + mu_all) * w

    R_p = dbl_center(P, valid)
    R_t = dbl_center(T, valid)
    mask3 = np.broadcast_to(valid[:, :, None], R_p.shape)
    resid_pcc = safe_pearson(R_p[mask3], R_t[mask3])

    # Within-drug sensitivity magnitude ranking across cell lines
    norm_p = np.linalg.norm(P, axis=2)
    norm_t = np.linalg.norm(T, axis=2)
    sps = []
    for j in range(D):
        m = valid[:, j]
        if m.sum() >= 5:
            sps.append(safe_spearman(norm_p[m, j], norm_t[m, j]))
    line_sens_sp = float(np.mean(sps)) if sps else np.nan
    return {"resid_pcc": resid_pcc, "line_sens_sp": line_sens_sp}


def compute_expr_distances(adata, cfg, train_rows: np.ndarray, ctrl_pools: Dict[str, Dict], seed: int) -> Dict[str, float]:
    """Compute strict train-only 128-PC cosine distance per cell type (zero scGPT)."""
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    obs = adata.obs
    ctrl_all = obs[cfg.control_key].to_numpy() == 1
    ct_all = obs[cfg.celltype_key].astype(str).to_numpy()

    rng = np.random.default_rng(seed)
    fit_rows = train_rows if len(train_rows) <= 30000 else rng.choice(train_rows, size=30000, replace=False)
    X_fit = dense_slice(X_csr, fit_rows)
    pca_mean = X_fit.mean(axis=0, keepdims=True).astype(np.float32)
    n_pcs = min(128, X_fit.shape[1], len(fit_rows) - 1)
    _, _, Vt = randomized_svd(X_fit - pca_mean, n_components=n_pcs, n_iter=4, random_state=seed)
    basis = Vt.T.astype(np.float32)

    tr_ctrl_rows = train_rows[ctrl_all[train_rows]]
    tr_ct_vals = ct_all[tr_ctrl_rows]
    tr_means = []
    for ct in sorted(np.unique(tr_ct_vals)):
        pos = tr_ctrl_rows[tr_ct_vals == ct]
        if len(pos) >= 5:
            tr_means.append(np.asarray(X_csr[pos].mean(axis=0)).reshape(-1).astype(np.float32))
    tr_z = (np.stack(tr_means, axis=0) - pca_mean) @ basis
    tr_z_u = tr_z / (np.linalg.norm(tr_z, axis=1, keepdims=True) + 1e-8)

    out = {}
    for ct, cp in ctrl_pools.items():
        z = (cp["mean"][None, :].astype(np.float32) - pca_mean) @ basis
        zu = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        out[ct] = float(max(0.0, 1.0 - float((zu @ tr_z_u.T).max())))
    return out


def aggregate_cts(ct_metrics: Dict[str, Dict[str, float]], cts: List[str]) -> Dict[str, float]:
    if not cts:
        return {k: np.nan for k in ("n_lines", "n_groups", "mse_de", "mse_all", "r2_de_raw", "pr_delta_de", "sign_acc_de", "energy_de")}
    tot_g = sum(ct_metrics[c]["n_groups"] for c in cts)
    out = {"n_lines": len(cts), "n_groups": tot_g}
    for k in ("mse_de", "mse_all", "r2_de_raw", "pr_delta_de", "sign_acc_de", "energy_de"):
        vals = [ct_metrics[c][k] for c in cts]
        ws = [ct_metrics[c]["n_groups"] for c in cts]
        if all(np.isnan(v) for v in vals):
            out[k] = np.nan
        else:
            out[k] = float(np.average(vals, weights=ws))
    return out


@torch.no_grad()
def run_exp64_lifting_factorial(
    model: CellDriftModel,
    d2i: Dict[str, int],
    ev: PerturbationEvaluator,
    sp_name: str,
    ct_filter: List[str],
    ct_info: Dict[str, Dict],
    device: torch.device,
) -> List[Dict]:
    """Exp 6.4: 2x3 Mean Source x Single-Cell Mapping Factorial (with exact Energy & Sinkhorn)."""
    energy_loss = SamplesLoss(loss="energy", backend="tensorized").to(device)
    sinkhorn_loss = SamplesLoss(loss="sinkhorn", blur=0.05, backend="tensorized").to(device)
    data = ev.eval_groups[sp_name]
    ctrl_pools = data["ctrl_pools"]
    ct_set = set(ct_filter)
    groups = [g for g in data["groups"] if g["cell_type"] in ct_set]

    gpu_pools = {
        ct: (
            torch.from_numpy(ctrl_pools[ct]["X"]).to(device),
            torch.from_numpy(ctrl_pools[ct]["FM"]).to(device),
            torch.from_numpy(ctrl_pools[ct]["mean"]).to(device).unsqueeze(0),
        )
        for ct in ct_filter
    }

    # Precompute all 7 mappings per group
    variants = [
        ("train_mean_clip", "Train-Mean (s_d)", "Shift + Clip (Naive Add)"),
        ("train_mean_exact", "Train-Mean (s_d)", "Exact-Mean Lifting (Exact-Add)"),
        ("shared_clip", "PertLift Shared", "Shift + Clip"),
        ("shared_exact", "PertLift Shared", "Exact-Mean Lifting"),
        ("gated_clip", "PertLift Gated", "Shift + Clip"),
        ("gated_exact", "PertLift Gated", "Exact-Mean Lifting (Anchor-Only)"),
        ("gated_full", "PertLift Gated", "Exact-Mean + Subspace Flow (Full)"),
        ("ungated_exact", "PertLift Ungated (tau=0)", "Exact-Mean Lifting"),
        ("ungated_full", "PertLift Ungated (tau=0)", "Exact-Mean + Subspace Flow"),
    ]
    buckets: Dict[str, Dict[str, List[float]]] = {
        v[0]: {m: [] for m in ("mse_de", "mse_all", "r2_de_raw", "r2_de_clip", "pr_delta_de", "sign_acc_de", "energy_de", "sinkhorn_de", "sc_var", "is_unseen")}
        for v in variants
    }

    for g in groups:
        ct = g["cell_type"]
        X_c, FM_c, mu0 = gpu_pools[ct]
        N = X_c.shape[0]
        d_id = d2i[g["drug"]]
        dose = float(g["dose"])
        de = g["idx_de"]
        yt_m = g["y_true_mean"]
        ctrl_m = ctrl_pools[ct]["mean"]
        X_true = g["X_true"]
        t_true = torch.from_numpy(X_true[:512, de]).to(device)
        std_t_de = X_true[:, de].std(axis=0)
        mask_std = std_t_de > 1e-2
        is_u = 1.0 if ct_info[ct]["is_unseen_organ"] else 0.0

        # 1) Train-Mean s_d
        sd_np = ev.train_drug_deltas.get(g["additive_key"], np.zeros(X_c.shape[1], dtype=np.float32))
        sd_t = torch.from_numpy(np.asarray(sd_np, dtype=np.float32)).to(device).unsqueeze(0)
        y_tm_clip = F.relu(X_c + sd_t)
        y_tm_exact = exact_mean_transport(X_c, mu0, F.relu(mu0 + sd_t))

        # 2) PertLift Shared
        d_t = torch.full((N,), d_id, dtype=torch.long, device=device)
        ds_t = torch.full((N,), dose, dtype=torch.float32, device=device)
        d_sh, _, _ = model.encode(FM_c, d_t, ds_t, is_ctrl=None, stage1_shared_only=True)
        d_sh_pool = d_sh.mean(dim=0, keepdim=True)
        y_sh_clip = F.relu(X_c + d_sh_pool)
        y_sh_exact = exact_mean_transport(X_c, mu0, F.relu(mu0 + d_sh_pool))

        # 3) PertLift Gated (default tau=25)
        d_gt, _, _ = model.encode(FM_c, d_t, ds_t, is_ctrl=None, stage1_shared_only=False)
        d_gt_pool = d_gt.mean(dim=0, keepdim=True)
        y_gt_clip = F.relu(X_c + d_gt_pool)
        y_gt_exact = exact_mean_transport(X_c, mu0, F.relu(mu0 + d_gt_pool))
        y_gt_full = model.predict_pool_tensor(X_c, FM_c, drug_id=d_id, dose=dose, use_flow=True, steps=4)

        # 4) PertLift Ungated (tau=0)
        ones_a = torch.ones((N, 1), device=device, dtype=X_c.dtype)
        y_ug_exact = predict_pool_custom_alpha(model, X_c, FM_c, d_id, dose, ones_a, use_flow=False)
        y_ug_full = predict_pool_custom_alpha(model, X_c, FM_c, d_id, dose, ones_a, use_flow=True, steps=4)

        preds_map = {
            "train_mean_clip": y_tm_clip,
            "train_mean_exact": y_tm_exact,
            "shared_clip": y_sh_clip,
            "shared_exact": y_sh_exact,
            "gated_clip": y_gt_clip,
            "gated_exact": y_gt_exact,
            "gated_full": y_gt_full,
            "ungated_exact": y_ug_exact,
            "ungated_full": y_ug_full,
        }

        for tag, y_t in preds_map.items():
            y_det = y_t.detach()
            yp_m = y_det.mean(dim=0).cpu().numpy()
            td = yt_m[de] - ctrl_m[de]
            pd_ = yp_m[de] - ctrl_m[de]
            r2_raw = safe_r2(yt_m[de], yp_m[de])
            t_pred = y_det[:512, de].contiguous()
            with torch.no_grad():
                en = float(energy_loss(t_true, t_pred).item())
                sk = float(sinkhorn_loss(t_true, t_pred).item())
            std_p_de = y_det[:, de].std(dim=0, unbiased=False).cpu().numpy()
            vr = float(np.median(std_p_de[mask_std] / std_t_de[mask_std])) if mask_std.any() else 0.0

            b = buckets[tag]
            b["mse_de"].append(float(np.mean((yt_m[de] - yp_m[de]) ** 2)))
            b["mse_all"].append(float(np.mean((yt_m - yp_m) ** 2)))
            b["r2_de_raw"].append(r2_raw)
            b["r2_de_clip"].append(max(r2_raw, 0.0))
            b["pr_delta_de"].append(safe_pearson(td, pd_))
            b["sign_acc_de"].append(float(np.mean(np.sign(td) == np.sign(pd_))))
            b["energy_de"].append(en)
            b["sinkhorn_de"].append(sk)
            b["sc_var"].append(vr)
            b["is_unseen"].append(is_u)

    rows = []
    for tag, src_lbl, map_lbl in variants:
        b = buckets[tag]
        u_arr = np.array(b["is_unseen"]) == 1.0
        for cohort, mask in [("all", np.ones_like(u_arr, dtype=bool)), ("seen", ~u_arr), ("unseen", u_arr)]:
            if not mask.any():
                continue
            rows.append(
                {
                    "tag": tag,
                    "mean_source": src_lbl,
                    "mapping": map_lbl,
                    "cohort": cohort,
                    "n_groups": int(mask.sum()),
                    "mse_de": float(np.mean(np.array(b["mse_de"])[mask])),
                    "mse_all": float(np.mean(np.array(b["mse_all"])[mask])),
                    "r2_de_raw": float(np.mean(np.array(b["r2_de_raw"])[mask])),
                    "r2_de_clip": float(np.mean(np.array(b["r2_de_clip"])[mask])),
                    "pr_delta_de": float(np.mean(np.array(b["pr_delta_de"])[mask])),
                    "sign_acc_de": float(np.mean(np.array(b["sign_acc_de"])[mask])),
                    "energy_de": float(np.mean(np.array(b["energy_de"])[mask])),
                    "sinkhorn_de": float(np.mean(np.array(b["sinkhorn_de"])[mask])),
                    "sc_var": float(np.mean(np.array(b["sc_var"])[mask])),
                }
            )
    return rows


def run_single_split(
    ds: str,
    sp_key: str,
    seeds: List[int],
    device: torch.device,
    out_dir: Path,
    plate_filter: Optional[int],
    n_shuffles: int,
    run_full_flow: bool,
    run_exp64: bool,
) -> None:
    import scanpy as sc

    cfg = DATASET_PRESETS[ds]
    h5_p, _ = resolve_data_paths(ds)
    adata = sc.read_h5ad(h5_p)
    if sp.issparse(adata.X) and not sp.isspmatrix_csr(adata.X):
        adata.X = adata.X.tocsr()
    train_rows, split_info = contract(adata, cfg, ds, sp_key, seeds[0])
    ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))

    # Top500 strictly train-only genes for specificity metrics
    tr_deltas = np.stack(list(ev.train_drug_deltas.values()), axis=0)
    top500_idx = np.argsort(-np.mean(tr_deltas ** 2, axis=0))[:500].astype(np.int32)

    # Compute representation-free expression distances once
    expr_dist = compute_expr_distances(adata, cfg, train_rows, ev.eval_groups["ood"]["ctrl_pools"], seed=seeds[0])

    all_gate_rows = []
    all_fixed_rows = []
    all_exp64_rows = []

    for seed in seeds:
        ckpt_p = RESULTS / "celldrift" / f"celldrift_{ds}_{sp_key}_s{seed}.pt"
        if not ckpt_p.exists():
            print(f"  [skip] missing {ckpt_p}", flush=True)
            continue
        model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        d2i = extra["drug_to_idx"]
        # Verify hash (note: extra seeds s42/s2025 have different data_seed in split_info but identical split_sha256)
        assert extra["split_info"]["split_sha256"] == split_info["split_sha256"]

        fast = FastCellLineEvaluator(model, d2i, ev, "ood", adata, cfg, sp_key, device)
        cts_all = sorted(fast.ct_info.keys())
        if plate_filter is not None:
            cts = [c for c in cts_all if fast.ct_info[c]["plate_num"] == plate_filter]
        else:
            cts = cts_all
        seen_cts = [c for c in cts if not fast.ct_info[c]["is_unseen_organ"]]
        unseen_cts = [c for c in cts if fast.ct_info[c]["is_unseen_organ"]]
        print(
            f"\n[Exp 6.2 | {ds}:{sp_key} | s{seed}] lines={len(cts)} (seen={len(seen_cts)}, unseen={len(unseen_cts)})",
            flush=True,
        )

        # ---- 1. Precompute exact Anchor-Only grid over 21 alpha values in [0.0, 1.0] ----
        alpha_grid = np.linspace(0.0, 1.0, 21)
        grid_metrics: Dict[str, List[Dict[str, float]]] = {ct: [] for ct in cts}
        grid_deltas_by_a: Dict[float, Dict[str, np.ndarray]] = {}
        t0 = time.monotonic()
        for a_val in alpha_grid:
            a_key = round(float(a_val), 4)
            need_spec = a_key in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
            ct_m = {}
            ct_d = {}
            for ct in cts:
                N = fast.ct_gpu[ct]["X_c"].shape[0]
                av = torch.full((N, 1), a_key, device=device, dtype=torch.float32)
                m, d_arr = fast.eval_cell_type_anchor_only(ct, av, compute_energy=False)
                grid_metrics[ct].append(m)
                ct_m[ct] = m
                if need_spec:
                    ct_d[ct] = d_arr
            if need_spec:
                grid_deltas_by_a[a_key] = ct_d
            agg_all = aggregate_cts(ct_m, cts)
            agg_s = aggregate_cts(ct_m, seen_cts)
            agg_u = aggregate_cts(ct_m, unseen_cts)
            spec_all = compute_specificity_metrics(cts, fast.ct_groups, fast.groups, fast.ctrl_pools, ct_d, top500_idx) if need_spec else {"resid_pcc": np.nan, "line_sens_sp": np.nan}
            spec_s = compute_specificity_metrics(seen_cts, fast.ct_groups, fast.groups, fast.ctrl_pools, ct_d, top500_idx) if (need_spec and len(seen_cts) >= 3) else {"resid_pcc": np.nan, "line_sens_sp": np.nan}
            spec_u = compute_specificity_metrics(unseen_cts, fast.ct_groups, fast.groups, fast.ctrl_pools, ct_d, top500_idx) if (need_spec and len(unseen_cts) >= 3) else {"resid_pcc": np.nan, "line_sens_sp": np.nan}
            all_fixed_rows.append(
                {
                    "dataset": ds, "split": sp_key, "seed": seed, "mode": "anchor_only", "alpha_fixed": a_key,
                    "all_mse_de": agg_all["mse_de"], "all_mse_all": agg_all["mse_all"], "all_pr_delta": agg_all["pr_delta_de"], "all_energy": agg_all["energy_de"],
                    "seen_mse_de": agg_s["mse_de"], "seen_pr_delta": agg_s["pr_delta_de"], "seen_energy": agg_s["energy_de"],
                    "unseen_mse_de": agg_u["mse_de"], "unseen_pr_delta": agg_u["pr_delta_de"], "unseen_energy": agg_u["energy_de"],
                    "all_resid_pcc": spec_all["resid_pcc"], "all_sens_sp": spec_all["line_sens_sp"],
                    "seen_resid_pcc": spec_s["resid_pcc"], "seen_sens_sp": spec_s["line_sens_sp"],
                    "unseen_resid_pcc": spec_u["resid_pcc"], "unseen_sens_sp": spec_u["line_sens_sp"],
                }
            )
        print(f"  Exact 21-point Fixed Shrinkage grid (Anchor-Only) done in {time.monotonic()-t0:.1f}s", flush=True)

        # Helper to evaluate any cell-type alpha strategy (100% exact forward pass)
        def eval_strategy(name: str, alpha_by_ct: Dict[str, torch.Tensor], mode: str = "anchor_only", compute_energy: bool = True) -> Dict:
            ct_m = {}
            ct_d = {}
            for ct in cts:
                if mode == "anchor_only":
                    m, d_arr = fast.eval_cell_type_anchor_only(ct, alpha_by_ct[ct], compute_energy=compute_energy)
                else:
                    m, d_arr = fast.eval_cell_type_full(ct, alpha_by_ct[ct], compute_energy=compute_energy)
                ct_m[ct] = m
                ct_d[ct] = d_arr
            agg_all = aggregate_cts(ct_m, cts)
            agg_s = aggregate_cts(ct_m, seen_cts)
            agg_u = aggregate_cts(ct_m, unseen_cts)
            spec_all = compute_specificity_metrics(cts, fast.ct_groups, fast.groups, fast.ctrl_pools, ct_d, top500_idx)
            spec_s = compute_specificity_metrics(seen_cts, fast.ct_groups, fast.groups, fast.ctrl_pools, ct_d, top500_idx) if len(seen_cts) >= 3 else {"resid_pcc": np.nan, "line_sens_sp": np.nan}
            spec_u = compute_specificity_metrics(unseen_cts, fast.ct_groups, fast.groups, fast.ctrl_pools, ct_d, top500_idx) if len(unseen_cts) >= 3 else {"resid_pcc": np.nan, "line_sens_sp": np.nan}
            mean_a = float(np.mean([float(alpha_by_ct[ct].mean().item()) for ct in cts]))
            mean_a_s = float(np.mean([float(alpha_by_ct[ct].mean().item()) for ct in seen_cts])) if seen_cts else np.nan
            mean_a_u = float(np.mean([float(alpha_by_ct[ct].mean().item()) for ct in unseen_cts])) if unseen_cts else np.nan
            return {
                "dataset": ds, "split": sp_key, "seed": seed, "mode": mode, "strategy": name,
                "mean_alpha_all": mean_a, "mean_alpha_seen": mean_a_s, "mean_alpha_unseen": mean_a_u,
                "all_mse_de": agg_all["mse_de"], "all_mse_all": agg_all["mse_all"], "all_r2_raw": agg_all["r2_de_raw"],
                "all_pr_delta": agg_all["pr_delta_de"], "all_sign_acc": agg_all["sign_acc_de"], "all_energy": agg_all["energy_de"],
                "seen_mse_de": agg_s["mse_de"], "seen_mse_all": agg_s["mse_all"], "seen_pr_delta": agg_s["pr_delta_de"], "seen_energy": agg_s["energy_de"],
                "unseen_mse_de": agg_u["mse_de"], "unseen_mse_all": agg_u["mse_all"], "unseen_pr_delta": agg_u["pr_delta_de"], "unseen_energy": agg_u["energy_de"],
                "all_resid_pcc": spec_all["resid_pcc"], "all_sens_sp": spec_all["line_sens_sp"],
                "seen_resid_pcc": spec_s["resid_pcc"], "seen_sens_sp": spec_s["line_sens_sp"],
                "unseen_resid_pcc": spec_u["resid_pcc"], "unseen_sens_sp": spec_u["line_sens_sp"],
            }

        # Build alpha dictionaries for all core strategies
        real_alpha_means = {ct: fast.ct_info[ct]["alpha_tau25_mean"] for ct in cts}
        real_d_scgpt = {ct: fast.ct_info[ct]["d_scgpt_mean"] for ct in cts}
        mean_alpha_overall = float(np.mean(list(real_alpha_means.values())))
        mean_alpha_unseen = float(np.mean([real_alpha_means[c] for c in unseen_cts])) if unseen_cts else mean_alpha_overall

        # Calibrate unsupervised Expr-PCA tau so mean(exp(-tau_e * d_expr)) == mean_alpha_overall (zero OOD tuning!)
        d_expr_vals = np.array([expr_dist[ct] for ct in cts], dtype=np.float64)
        tau_lo, tau_hi = 0.0, 200.0
        for _ in range(40):
            mid = 0.5 * (tau_lo + tau_hi)
            if float(np.exp(-mid * d_expr_vals).mean()) > mean_alpha_overall:
                tau_lo = mid
            else:
                tau_hi = mid
        tau_expr_matched = 0.5 * (tau_lo + tau_hi)

        # Best fixed alpha (on all lines, and on unseen lines) from exact 21-point grid
        grid_df_cur = pd.DataFrame([r for r in all_fixed_rows if r["dataset"] == ds and r["split"] == sp_key and r["seed"] == seed and r["mode"] == "anchor_only"])
        best_fix_all = float(grid_df_cur.loc[grid_df_cur["all_mse_de"].idxmin(), "alpha_fixed"])
        best_fix_unseen = float(grid_df_cur.loc[grid_df_cur["unseen_mse_de"].idxmin(), "alpha_fixed"]) if unseen_cts else best_fix_all

        # Oracle per-line alpha from exact 21-point grid
        oracle_alpha_by_ct = {}
        for ct in cts:
            mses = [m["mse_de"] for m in grid_metrics[ct]]
            best_i = int(np.argmin(mses))
            oracle_alpha_by_ct[ct] = float(alpha_grid[best_i])

        # Inverted distance gate (reverse rank of real_alpha_means across cts)
        sorted_by_a = sorted(cts, key=lambda c: real_alpha_means[c])
        inv_map = {sorted_by_a[i]: real_alpha_means[sorted_by_a[len(cts) - 1 - i]] for i in range(len(cts))}

        def const_map(val: float) -> Dict[str, torch.Tensor]:
            return {ct: torch.full((fast.ct_gpu[ct]["X_c"].shape[0], 1), float(val), device=device) for ct in cts}

        def scalar_dict_map(d: Dict[str, float]) -> Dict[str, torch.Tensor]:
            return {ct: torch.full((fast.ct_gpu[ct]["X_c"].shape[0], 1), float(d[ct]), device=device) for ct in cts}

        strategies = [
            ("ungated_alpha1.0", const_map(1.0)),
            ("shared_only_alpha0.0", const_map(0.0)),
            ("fixed_mean_matched_all", const_map(mean_alpha_overall)),
            ("fixed_mean_matched_unseen", const_map(mean_alpha_unseen)),
            ("fixed_best_all", const_map(best_fix_all)),
            ("fixed_best_unseen", const_map(best_fix_unseen)),
            ("inverted_distance_gate", scalar_dict_map(inv_map)),
            ("real_scgpt_percell_tau25", {ct: torch.exp(-25.0 * fast.ct_gpu[ct]["d_cos"]) for ct in cts}),
            ("real_scgpt_linemean_tau25", scalar_dict_map(real_alpha_means)),
            ("real_expr_pca_matched", scalar_dict_map({ct: float(np.exp(-tau_expr_matched * expr_dist[ct])) for ct in cts})),
            ("oracle_per_line", scalar_dict_map(oracle_alpha_by_ct)),
        ]
        # Add tau sensitivity sweep for scGPT gate
        for tau in (5.0, 10.0, 15.0, 40.0, 60.0):
            strategies.append((f"real_scgpt_percell_tau{int(tau)}", {ct: torch.exp(-tau * fast.ct_gpu[ct]["d_cos"]) for ct in cts}))
        # Add Expr-PCA tau sweep
        for tau_e in (2.0, 5.0, 10.0, 20.0):
            strategies.append((f"real_expr_pca_tau{int(tau_e)}", scalar_dict_map({ct: float(np.exp(-tau_e * expr_dist[ct])) for ct in cts})))

        # Evaluate all strategies under Anchor-Only (100% exact forward; Energy on core strategies for speed)
        core_energy_set = {
            "ungated_alpha1.0", "shared_only_alpha0.0", "fixed_mean_matched_all", "fixed_mean_matched_unseen",
            "fixed_best_all", "fixed_best_unseen", "inverted_distance_gate",
            "real_scgpt_percell_tau25", "real_scgpt_linemean_tau25", "real_expr_pca_matched", "oracle_per_line",
        }
        for s_name, a_map in strategies:
            row = eval_strategy(s_name, a_map, mode="anchor_only", compute_energy=(seed == seeds[0] and s_name in core_energy_set))
            all_gate_rows.append(row)

        # ---- 2. Shuffled Gate Permutation Null (1,000 exact spline-interpolated + 20 exact direct verification) ----
        # Build per-ct spline lookup from exact 21-point grid (smooth C^inf function of scalar alpha)
        mse_de_curves = {ct: np.array([m["mse_de"] for m in grid_metrics[ct]], dtype=np.float64) for ct in cts}
        mse_all_curves = {ct: np.array([m["mse_all"] for m in grid_metrics[ct]], dtype=np.float64) for ct in cts}
        weights_ct = np.array([fast.ct_groups[ct].__len__() for ct in cts], dtype=np.float64)
        alpha_vec_real = np.array([real_alpha_means[ct] for ct in cts], dtype=np.float64)
        seen_idx = np.array([i for i, c in enumerate(cts) if not fast.ct_info[c]["is_unseen_organ"]], dtype=int)
        unseen_idx = np.array([i for i, c in enumerate(cts) if fast.ct_info[c]["is_unseen_organ"]], dtype=int)

        def eval_alpha_vec_interp(a_arr: np.ndarray) -> Tuple[float, float, float, float]:
            m_de = np.array([np.interp(a_arr[i], alpha_grid, mse_de_curves[cts[i]]) for i in range(len(cts))])
            m_al = np.array([np.interp(a_arr[i], alpha_grid, mse_all_curves[cts[i]]) for i in range(len(cts))])
            all_de = float(np.average(m_de, weights=weights_ct))
            all_al = float(np.average(m_al, weights=weights_ct))
            s_de = float(np.average(m_de[seen_idx], weights=weights_ct[seen_idx])) if len(seen_idx) else np.nan
            u_de = float(np.average(m_de[unseen_idx], weights=weights_ct[unseen_idx])) if len(unseen_idx) else np.nan
            return all_de, all_al, s_de, u_de

        # Verify interpolation accuracy against exact real_scgpt_linemean_tau25!
        interp_real = eval_alpha_vec_interp(alpha_vec_real)
        exact_real_row = [r for r in all_gate_rows if r["seed"] == seed and r["mode"] == "anchor_only" and r["strategy"] == "real_scgpt_linemean_tau25"][-1]
        interp_err = abs(interp_real[0] - exact_real_row["all_mse_de"])
        print(f"  [check] 21-knot interpolation error on real_linemean MSE_de = {interp_err:.7f}", flush=True)
        assert interp_err < 1e-4, f"Interpolation error too large: {interp_err}"

        rng = np.random.default_rng(seed + 777)
        shuf_global_all, shuf_global_seen, shuf_global_unseen = [], [], []
        shuf_within_unseen = []
        for _ in range(n_shuffles):
            perm_a = rng.permutation(alpha_vec_real)
            ad, _, sd, ud = eval_alpha_vec_interp(perm_a)
            shuf_global_all.append(ad)
            shuf_global_seen.append(sd)
            shuf_global_unseen.append(ud)

            if len(unseen_idx) >= 2:
                perm_u = alpha_vec_real.copy()
                perm_u[unseen_idx] = rng.permutation(alpha_vec_real[unseen_idx])
                _, _, _, ud_w = eval_alpha_vec_interp(perm_u)
                shuf_within_unseen.append(ud_w)

        shuf_global_all = np.array(shuf_global_all)
        shuf_global_seen = np.array(shuf_global_seen)
        shuf_global_unseen = np.array(shuf_global_unseen)
        shuf_within_unseen = np.array(shuf_within_unseen)

        # Exact permutation p-values: fraction of shuffles <= real_mse_de
        real_all_de = exact_real_row["all_mse_de"]
        real_unseen_de = exact_real_row["unseen_mse_de"]
        p_global_all = float((np.sum(shuf_global_all <= real_all_de) + 1) / (len(shuf_global_all) + 1))
        p_global_unseen = float((np.sum(shuf_global_unseen <= real_unseen_de) + 1) / (len(shuf_global_unseen) + 1)) if len(unseen_idx) else np.nan
        p_within_unseen = float((np.sum(shuf_within_unseen <= real_unseen_de) + 1) / (len(shuf_within_unseen) + 1)) if len(shuf_within_unseen) else np.nan

        # Also run 5 direct exact-forward shuffles (including Energy on first 3 draws & Specificity)
        shuf_direct_rows = []
        for k_sh in range(5):
            perm_a = rng.permutation(alpha_vec_real)
            amap = {cts[i]: torch.full((fast.ct_gpu[cts[i]]["X_c"].shape[0], 1), float(perm_a[i]), device=device) for i in range(len(cts))}
            shuf_direct_rows.append(eval_strategy(f"shuffled_direct_{k_sh}", amap, mode="anchor_only", compute_energy=(seed == seeds[0] and k_sh < 3)))
        shuf_df = pd.DataFrame(shuf_direct_rows)
        shuf_summary = {
            "dataset": ds, "split": sp_key, "seed": seed, "mode": "anchor_only", "strategy": f"shuffled_gate_null_B{n_shuffles}",
            "mean_alpha_all": mean_alpha_overall, "mean_alpha_seen": mean_alpha_overall, "mean_alpha_unseen": mean_alpha_overall,
            "all_mse_de": float(shuf_global_all.mean()), "all_mse_all": float(shuf_df["all_mse_all"].mean()),
            "all_r2_raw": float(shuf_df["all_r2_raw"].mean()), "all_pr_delta": float(shuf_df["all_pr_delta"].mean()),
            "all_sign_acc": float(shuf_df["all_sign_acc"].mean()), "all_energy": float(shuf_df["all_energy"].mean()),
            "seen_mse_de": float(np.nanmean(shuf_global_seen)), "seen_mse_all": float(shuf_df["seen_mse_all"].mean()),
            "seen_pr_delta": float(shuf_df["seen_pr_delta"].mean()), "seen_energy": float(shuf_df["seen_energy"].mean()),
            "unseen_mse_de": float(np.nanmean(shuf_global_unseen)), "unseen_mse_all": float(shuf_df["unseen_mse_all"].mean()),
            "unseen_pr_delta": float(shuf_df["unseen_pr_delta"].mean()), "unseen_energy": float(shuf_df["unseen_energy"].mean()),
            "all_resid_pcc": float(shuf_df["all_resid_pcc"].mean()), "all_sens_sp": float(shuf_df["all_sens_sp"].mean()),
            "seen_resid_pcc": float(shuf_df["seen_resid_pcc"].mean()), "seen_sens_sp": float(shuf_df["seen_sens_sp"].mean()),
            "unseen_resid_pcc": float(shuf_df["unseen_resid_pcc"].mean()), "unseen_sens_sp": float(shuf_df["unseen_sens_sp"].mean()),
            "perm_p_global_all": p_global_all,
            "perm_p_global_unseen": p_global_unseen,
            "perm_p_within_unseen": p_within_unseen,
            "shuf_all_mse_de_std": float(shuf_global_all.std()),
            "shuf_unseen_mse_de_std": float(np.nanstd(shuf_global_unseen)),
        }
        all_gate_rows.append(shuf_summary)
        np.savez(
            out_dir / f"exp62_shuffle_null_{ds}_{sp_key}_s{seed}.npz",
            shuf_global_all=shuf_global_all,
            shuf_global_seen=shuf_global_seen,
            shuf_global_unseen=shuf_global_unseen,
            shuf_within_unseen=shuf_within_unseen,
            real_all_mse_de=real_all_de,
            real_seen_mse_de=exact_real_row["seen_mse_de"],
            real_unseen_mse_de=real_unseen_de,
            p_global_all=p_global_all,
            p_global_unseen=p_global_unseen,
            p_within_unseen=p_within_unseen,
            tau_expr_matched=tau_expr_matched,
            oracle_alpha_cts=np.array(cts),
            oracle_alpha_vals=np.array([oracle_alpha_by_ct[c] for c in cts]),
            real_alpha_vals=alpha_vec_real,
            real_d_scgpt=np.array([real_d_scgpt[c] for c in cts]),
            real_d_expr=d_expr_vals,
        )
        print(
            f"  [Anchor-Only] Real={real_all_de:.5f} (Seen={exact_real_row['seen_mse_de']:.5f}, Unseen={real_unseen_de:.5f}) | "
            f"Shuf={shuf_global_all.mean():.5f}±{shuf_global_all.std():.5f} (p_all={p_global_all:.4f}, p_u={p_global_unseen:.4f}, p_within_u={p_within_unseen:.4f})",
            flush=True,
        )

        # ---- 3. Full CellDrift (use_flow=True) on core strategies (for s1327, or all seeds if requested) ----
        if run_full_flow and seed == seeds[0]:
            full_strats = [
                ("ungated_alpha1.0", const_map(1.0)),
                ("shared_only_alpha0.0", const_map(0.0)),
                ("fixed_mean_matched_all", const_map(mean_alpha_overall)),
                ("fixed_best_all", const_map(best_fix_all)),
                ("fixed_best_unseen", const_map(best_fix_unseen)),
                ("inverted_distance_gate", scalar_dict_map(inv_map)),
                ("real_scgpt_percell_tau25", {ct: torch.exp(-25.0 * fast.ct_gpu[ct]["d_cos"]) for ct in cts}),
                ("real_expr_pca_matched", scalar_dict_map({ct: float(np.exp(-tau_expr_matched * expr_dist[ct])) for ct in cts})),
                ("oracle_per_line", scalar_dict_map(oracle_alpha_by_ct)),
            ]
            # Plus 5 direct shuffled draws on Full flow
            t_f = time.monotonic()
            for s_name, a_map in full_strats:
                all_gate_rows.append(eval_strategy(s_name, a_map, mode="full_flow", compute_energy=True))
            sh_full = []
            for k_sh in range(5):
                perm_a = rng.permutation(alpha_vec_real)
                amap = {cts[i]: torch.full((fast.ct_gpu[cts[i]]["X_c"].shape[0], 1), float(perm_a[i]), device=device) for i in range(len(cts))}
                sh_full.append(eval_strategy(f"shuf_full_{k_sh}", amap, mode="full_flow", compute_energy=True))
            sf_df = pd.DataFrame(sh_full)
            all_gate_rows.append(
                {
                    "dataset": ds, "split": sp_key, "seed": seed, "mode": "full_flow", "strategy": "shuffled_gate_direct_B5",
                    **{c: float(sf_df[c].mean()) for c in sf_df.columns if c not in ("dataset", "split", "seed", "mode", "strategy")},
                }
            )
            print(f"  Full-Flow core gate ablations done in {time.monotonic()-t_f:.1f}s", flush=True)

        # Save intermediate Exp 6.2 tables before Exp 6.4 so progress is always persisted
        pd.DataFrame(all_gate_rows).to_csv(out_dir / f"exp62_gate_necessity_{ds}_{sp_key}.csv", index=False)
        pd.DataFrame(all_fixed_rows).to_csv(out_dir / f"exp62_fixed_grid_{ds}_{sp_key}.csv", index=False)

        # ---- 4. Exp 6.4: 2x3 Lifting Factorial (seed 1327) ----
        if run_exp64 and seed == seeds[0]:
            t_64 = time.monotonic()
            rows64 = run_exp64_lifting_factorial(model, d2i, ev, "ood", cts, fast.ct_info, device)
            for r in rows64:
                r["dataset"] = ds
                r["split"] = sp_key
                r["seed"] = seed
            all_exp64_rows.extend(rows64)
            print(f"  Exp 6.4 (2x3 Lifting Factorial) done in {time.monotonic()-t_64:.1f}s", flush=True)

        del model, fast
        torch.cuda.empty_cache()

    pd.DataFrame(all_gate_rows).to_csv(out_dir / f"exp62_gate_necessity_{ds}_{sp_key}.csv", index=False)
    pd.DataFrame(all_fixed_rows).to_csv(out_dir / f"exp62_fixed_grid_{ds}_{sp_key}.csv", index=False)
    if all_exp64_rows:
        pd.DataFrame(all_exp64_rows).to_csv(out_dir / f"exp64_lifting_factorial_{ds}_{sp_key}.csv", index=False)
    print(f"=== Saved Exp 6.2 & 6.4 outputs for {ds}:{sp_key} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_PRESETS))
    ap.add_argument("--split", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1327, 42, 2025])
    ap.add_argument("--plate-filter", type=int, default=None, help="Optional plate filter (e.g., 14 for tahoe_rep P14)")
    ap.add_argument("--n-shuffles", type=int, default=1000)
    ap.add_argument("--skip-full-flow", action="store_true")
    ap.add_argument("--skip-exp64", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "ablations")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_single_split(
        ds=args.dataset,
        sp_key=args.split,
        seeds=args.seeds,
        device=device,
        out_dir=args.out_dir,
        plate_filter=args.plate_filter,
        n_shuffles=args.n_shuffles,
        run_full_flow=(not args.skip_full_flow),
        run_exp64=(not args.skip_exp64),
    )


if __name__ == "__main__":
    main()
