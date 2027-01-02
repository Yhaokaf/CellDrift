#!/usr/bin/env python3
"""Fast, leak-free extraction of reliability features, strict Shared/Ungated components,
exact Output-Space risk sufficient statistics, and 21-node Version-II Internal FiLM curves.

Performance & Protocol Guarantees:
  - Uses single-matmul sparse group averaging (`S @ X_csr`) instead of 30,000 Python CSR slices
    (>50x faster, bit-exact float32 means).
  - Loads each dataset H5AD ONCE across multiple splits/seeds.
  - Strict split_sha256 verification via protocol.contract() and verify().
  - Strict Shared Reference (`strict_shared`) preserves identical drug encoding (`struct_only=False`)
    and ONLY disables cell-dependent correction (`delta_cell + delta_spec`), while also exporting
    `stage1_shared` (`struct_only=True`) solely for explicit Section 4.6 auditing.
  - All PCA bases, centroids, Mahalanobis inverses, MMD bandwidths, and drug variability statistics
    are fitted strictly on outer `train` cells & groups (zero OOD/test leakage).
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
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "scripts" / "baseline"
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import (  # noqa: E402
    CellDriftModel,
    DATASET_PRESETS,
    build_drug_fingerprints,
    load_dataset_and_drugs,
)
from celldrift.reliability import (  # noqa: E402
    ReliabilityFeatureExtractor,
    compute_group_geometry,
    encode_strict_components,
)
from common import dense_slice, resolve_data_paths  # noqa: E402
from protocol import RESULTS, contract, verify  # noqa: E402

FIVE_ORGAN_FOLDS = {
    "split": {"Breast", "CNS/Brain", "Uterus"},
    "split2": {"Pancreas", "Liver"},
    "split3": {"Skin", "Esophagus/Stomach"},
    "split4": {"Bowel"},
    "split5": {"Lung"},
}

OUT_CACHE_ROOT = ROOT / "outputs" / "section7_reliability" / "caches"


def fast_sparse_group_means(
    X_mat,
    row_indices: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """Exact float32 group means for M groups in ONE sparse matmul (<1s for 30,000 groups)."""
    counts = np.bincount(group_codes, minlength=n_groups).astype(np.float32)
    weights = 1.0 / np.maximum(counts[group_codes], 1.0)
    S = sp.csr_matrix(
        (weights, (group_codes, row_indices)),
        shape=(n_groups, X_mat.shape[0]),
        dtype=np.float32,
    )
    M = S @ X_mat
    return M.toarray().astype(np.float32) if sp.issparse(M) else np.asarray(M, dtype=np.float32)


def prepare_strict_train_and_eval_fast(
    adata,
    cfg,
    split_key: str,
    train_rows: np.ndarray,
    eval_split: str = "ood",
    seed: int = 1327,
) -> Dict:
    """Fast replacement for PerturbationEvaluator + train stats using single-matmul sparse group means."""
    t0 = time.monotonic()
    obs = adata.obs
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    FM_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
    var_names = adata.var_names
    var_to_idx = {str(v): i for i, v in enumerate(var_names)}
    de_genes = adata.uns[cfg.degs_key]

    sp_vals = obs[split_key].astype(str).to_numpy()
    ctrl_all = obs[cfg.control_key].to_numpy() == 1
    ct_all = obs[cfg.celltype_key].astype(str).to_numpy()
    comb_all = obs[cfg.pert_category].astype(str).to_numpy()
    drug_all = obs[cfg.perturbation_key].astype(str).to_numpy()
    dose_all = obs[cfg.dose_key].to_numpy(dtype=np.float64)
    add_all = obs[cfg.additive_key].astype(str).to_numpy()

    # 1. Strict train control pools (from train_rows ONLY)
    tr_ctrl_rows = train_rows[ctrl_all[train_rows]]
    tr_ctrl_pools: Dict[str, Dict[str, np.ndarray]] = {}
    for ct in sorted(np.unique(ct_all[tr_ctrl_rows])):
        pos = tr_ctrl_rows[ct_all[tr_ctrl_rows] == ct]
        if len(pos) < 5:
            continue
        Xc = dense_slice(X_csr, pos)
        tr_ctrl_pools[ct] = {"X": Xc, "FM": FM_all[pos].copy(), "mean": Xc.mean(axis=0)}

    # 2. Strict train group means via ONE sparse matmul (for train_drug_deltas & drug reliability stats)
    tr_trt_rows = train_rows[~ctrl_all[train_rows]]
    seen_train_cts = set(np.unique(ct_all[tr_trt_rows]).tolist())
    seen_train_drugs = set(np.unique(drug_all[tr_trt_rows]).tolist())

    df_tr = pd.DataFrame({
        "comb": comb_all[tr_trt_rows],
        "ct": ct_all[tr_trt_rows],
        "drug": drug_all[tr_trt_rows],
        "akey": add_all[tr_trt_rows],
        "pos": tr_trt_rows,
    })
    # Keep only rows whose ct has a valid train ctrl pool
    df_tr = df_tr[df_tr["ct"].isin(tr_ctrl_pools)].copy()
    g_keys = df_tr["comb"] + "\t" + df_tr["ct"]
    codes, uniques = pd.factorize(g_keys, sort=False)
    cnts = np.bincount(codes, minlength=len(uniques))
    valid_g = cnts > 5  # matches PerturbationEvaluator (len(sub) > 5)
    # Remap only valid groups
    keep_rows = valid_g[codes]
    df_tr_v = df_tr.loc[keep_rows].reset_index(drop=True)
    codes_v, _ = pd.factorize((df_tr_v["comb"] + "\t" + df_tr_v["ct"]), sort=False)
    n_tr_g = int(codes_v.max()) + 1 if len(codes_v) > 0 else 0
    tr_means = fast_sparse_group_means(X_csr, df_tr_v["pos"].to_numpy(), codes_v, n_tr_g) if n_tr_g > 0 else np.zeros((0, adata.n_vars), dtype=np.float32)

    # First row metadata per group
    first_idx = np.zeros(n_tr_g, dtype=np.int64)
    seen_g = np.zeros(n_tr_g, dtype=bool)
    for ri, c in enumerate(codes_v):
        if not seen_g[c]:
            first_idx[c] = ri
            seen_g[c] = True
    ct_g = df_tr_v["ct"].to_numpy()[first_idx]
    dr_g = df_tr_v["drug"].to_numpy()[first_idx]
    ak_g = df_tr_v["akey"].to_numpy()[first_idx]

    deltas_by_drug: Dict[str, List[np.ndarray]] = {}
    deltas_by_akey: Dict[str, List[np.ndarray]] = {}
    for gi in range(n_tr_g):
        dl = tr_means[gi] - tr_ctrl_pools[ct_g[gi]]["mean"]
        deltas_by_drug.setdefault(str(dr_g[gi]), []).append(dl)
        deltas_by_akey.setdefault(str(ak_g[gi]), []).append(dl)
    train_drug_deltas = {k: np.mean(vs, axis=0).astype(np.float32) for k, vs in deltas_by_akey.items()}

    if train_drug_deltas:
        score = np.mean(np.stack(list(train_drug_deltas.values()), axis=0) ** 2, axis=0)
        top500_idx = np.argsort(-score)[: min(500, len(score))].astype(np.int32)
    else:
        top500_idx = np.arange(min(500, adata.n_vars), dtype=np.int32)

    rng = np.random.default_rng(seed)
    fit_rows = train_rows if len(train_rows) <= 30000 else rng.choice(train_rows, size=30000, replace=False)
    pca_fit_X = dense_slice(X_csr, fit_rows)

    # 3. Eval split control pools & treated group means via ONE sparse matmul!
    eval_label = "test" if eval_split == "iid" else "ood"
    ev_ctrl_pools: Dict[str, Dict[str, np.ndarray]] = {}
    ev_ctrl_rows = np.flatnonzero((sp_vals == eval_label) & ctrl_all)
    for ct in sorted(np.unique(ct_all[ev_ctrl_rows])):
        pos = ev_ctrl_rows[ct_all[ev_ctrl_rows] == ct]
        if len(pos) < 5:
            continue
        Xc = dense_slice(X_csr, pos)
        ev_ctrl_pools[ct] = {"X": Xc, "FM": FM_all[pos].copy(), "mean": Xc.mean(axis=0)}

    ev_trt_rows = np.flatnonzero((sp_vals == eval_label) & (~ctrl_all))
    df_ev = pd.DataFrame({
        "comb": comb_all[ev_trt_rows],
        "ct": ct_all[ev_trt_rows],
        "drug": drug_all[ev_trt_rows],
        "dose": dose_all[ev_trt_rows],
        "akey": add_all[ev_trt_rows],
        "pos": ev_trt_rows,
    })
    # Match PerturbationEvaluator exact group ordering (sorted by comb) & filters
    valid_combs = []
    comb_to_pos = {}
    for comb, sub in df_ev.groupby("comb", observed=True, sort=True):
        if len(sub) <= 5:
            continue
        c_low = str(comb).lower()
        if "dmso" in c_low or "control" in c_low:
            continue
        if comb not in de_genes:
            continue
        ct = str(sub["ct"].iloc[0])
        if ct not in ev_ctrl_pools:
            continue
        idx_de = np.array([var_to_idx[g] for g in de_genes[comb] if g in var_to_idx], dtype=np.int64)
        idx_de.sort()
        if len(idx_de) < 2:
            continue
        valid_combs.append((str(comb), ct, str(sub["drug"].iloc[0]), float(sub["dose"].iloc[0]), str(sub["akey"].iloc[0]), idx_de, sub["pos"].to_numpy()))

    n_ev_g = len(valid_combs)
    if n_ev_g > 0:
        all_ev_pos = np.concatenate([x[6] for x in valid_combs])
        all_ev_codes = np.concatenate([np.full(len(x[6]), gi, dtype=np.int64) for gi, x in enumerate(valid_combs)])
        ev_means = fast_sparse_group_means(X_csr, all_ev_pos, all_ev_codes, n_ev_g)
    else:
        ev_means = np.zeros((0, adata.n_vars), dtype=np.float32)

    eval_groups = []
    for gi, (comb, ct, dr, ds, ak, idx_de, pos_arr) in enumerate(valid_combs):
        eval_groups.append({
            "comb": comb,
            "cell_type": ct,
            "drug": dr,
            "dose": ds,
            "additive_key": ak,
            "idx_de": idx_de,
            "y_true_mean": ev_means[gi],
            "n_treated": int(len(pos_arr)),
        })

    print(
        f"  [fast prep] {split_key} ({eval_split}): {n_tr_g} train groups, {n_ev_g} eval groups in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "tr_ctrl_pools": tr_ctrl_pools,
        "deltas_by_drug": deltas_by_drug,
        "train_drug_deltas": train_drug_deltas,
        "top500_idx": top500_idx,
        "pca_fit_X": pca_fit_X,
        "seen_train_cts": seen_train_cts,
        "seen_train_drugs": seen_train_drugs,
        "ev_ctrl_pools": ev_ctrl_pools,
        "eval_groups": eval_groups,
    }


@torch.no_grad()
def compute_batched_strict_components(
    model: CellDriftModel,
    d2i: Dict[str, int],
    ctrl_pools: Dict[str, Dict],
    groups: List[Dict],
    device: torch.device,
    respect_drug_alpha: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batched GPU computation of strict_shared, stage1_shared, ungated, orig_gated
    (10-20x faster than per-group calls, bit-identical outputs)."""
    N_g = len(groups)
    G = model.num_genes
    d_sh_s = np.zeros((N_g, G), dtype=np.float32)
    d_sh_1 = np.zeros((N_g, G), dtype=np.float32)
    d_ug = np.zeros((N_g, G), dtype=np.float32)
    d_og = np.zeros((N_g, G), dtype=np.float32)
    a_orig_mean = np.zeros(N_g, dtype=np.float32)
    a_drug_val = np.zeros(N_g, dtype=np.float32)

    by_ct: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        by_ct.setdefault(g["cell_type"], []).append(i)

    # Precompute per-(drug, dose) tensors once
    drug_cache = {}
    for g in groups:
        key = (g["drug"], float(g["dose"]))
        if key in drug_cache:
            continue
        d_t = torch.tensor([d2i[g["drug"]]], dtype=torch.long, device=device)
        ds_t = torch.tensor([float(g["dose"])], dtype=torch.float32, device=device)
        h_d = model.encode_drug(d_t, ds_t, struct_only=False)
        sh_s = model.shared_head(h_d)
        h_d1 = model.encode_drug(d_t, ds_t, struct_only=(model.stage1_struct_only and model.use_fingerprints))
        sh_1 = model.shared_head(h_d1)
        a_dr = (
            model.compute_drug_manifold_alpha(d_t)
            if respect_drug_alpha
            else torch.ones((1, 1), device=device, dtype=torch.float32)
        )
        drug_cache[key] = (h_d, sh_s, sh_1, a_dr)

    for ct, g_idxs in by_ct.items():
        FM_c = torch.from_numpy(ctrl_pools[ct]["FM"]).to(device)
        N_c = FM_c.shape[0]
        e0_n = F.normalize(FM_c, p=2, dim=-1)
        h_c = model.fm_encoder(e0_n)
        gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
        tg = 0.5 * torch.tanh(gamma)
        tb = 0.5 * torch.tanh(beta)

        sim_max = (e0_n @ model.train_centroids.T).max(dim=-1, keepdim=True).values
        d_cos = (1.0 - sim_max).clamp(min=0.0)
        a_orig = torch.exp(-model.ood_tau * d_cos) if model.ood_tau > 0 else torch.ones_like(d_cos)  # [N_c, 1]
        a_orig_scalar = float(a_orig.mean().item())

        # Precompute dose-specific cell_base_head (ungated and orig-gated)
        cb_ug, cb_og = {}, {}
        if model.use_fingerprints:
            for gi in g_idxs:
                ds = float(groups[gi]["dose"])
                if ds not in cb_ug:
                    df = torch.log1p(torch.full((N_c, 1), max(ds, 0.0), device=device, dtype=torch.float32))
                    cb_raw = model.cell_base_head(torch.cat([h_c, df], dim=-1))  # [N_c, G]
                    cb_ug[ds] = cb_raw.mean(dim=0, keepdim=True)
                    cb_og[ds] = (a_orig * cb_raw).mean(dim=0, keepdim=True)

        H = h_c.shape[1]
        drug_chunk = max(1, min(16, 6400 // max(N_c, 1)))
        for st in range(0, len(g_idxs), drug_chunk):
            ed = min(st + drug_chunk, len(g_idxs))
            sub_g = g_idxs[st:ed]
            Bd = len(sub_g)
            h_d_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][0] for gi in sub_g], dim=0)
            sh_s_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][1] for gi in sub_g], dim=0)
            sh_1_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][2] for gi in sub_g], dim=0)
            a_dr_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][3] for gi in sub_g], dim=0)  # [Bd, 1]

            # 1) Ungated (alpha_cell = 1.0)
            aj_ug = a_dr_b.unsqueeze(1)  # [Bd, 1, 1]
            h_int_ug = (1.0 + aj_ug * tg.unsqueeze(0)) * h_d_b.unsqueeze(1) + aj_ug * tb.unsqueeze(0)
            sp_ug = (aj_ug * model.spec_head(h_int_ug.reshape(Bd * N_c, H)).reshape(Bd, N_c, G)).mean(dim=1)
            del_ug = sh_s_b + sp_ug
            if model.use_fingerprints:
                del_ug = del_ug + torch.cat([cb_ug[float(groups[gi]["dose"])] for gi in sub_g], dim=0)

            # 2) Original gated (alpha_cell = a_orig [N_c, 1])
            aj_og = a_dr_b.unsqueeze(1) * a_orig.unsqueeze(0)  # [Bd, N_c, 1]
            h_int_og = (1.0 + aj_og * tg.unsqueeze(0)) * h_d_b.unsqueeze(1) + aj_og * tb.unsqueeze(0)
            sp_og = (aj_og * model.spec_head(h_int_og.reshape(Bd * N_c, H)).reshape(Bd, N_c, G)).mean(dim=1)
            del_og = sh_s_b + sp_og
            if model.use_fingerprints:
                del_og = del_og + torch.cat([cb_og[float(groups[gi]["dose"])] for gi in sub_g], dim=0)

            sh_s_np = sh_s_b.cpu().numpy()
            sh_1_np = sh_1_b.cpu().numpy()
            ug_np = del_ug.cpu().numpy()
            og_np = del_og.cpu().numpy()
            adr_np = a_dr_b.squeeze(1).cpu().numpy()
            for li, gi in enumerate(sub_g):
                d_sh_s[gi] = sh_s_np[li]
                d_sh_1[gi] = sh_1_np[li]
                d_ug[gi] = ug_np[li]
                d_og[gi] = og_np[li]
                a_orig_mean[gi] = a_orig_scalar
                a_drug_val[gi] = adr_np[li]

    return d_sh_s, d_sh_1, d_ug, d_og, a_orig_mean, a_drug_val


@torch.no_grad()
def compute_internal_film_grid_fast(
    model: CellDriftModel,
    d2i: Dict[str, int],
    ctrl_pools: Dict[str, Dict],
    groups: List[Dict],
    top500_idx: np.ndarray,
    device: torch.device,
    grid_alphas: np.ndarray,
    respect_drug_alpha: bool = True,
) -> Dict[str, np.ndarray]:
    N_g = len(groups)
    K = len(grid_alphas)
    mse_de = np.zeros((N_g, K), dtype=np.float32)
    mse_top500 = np.zeros((N_g, K), dtype=np.float32)
    mse_all = np.zeros((N_g, K), dtype=np.float32)

    by_ct: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        by_ct.setdefault(g["cell_type"], []).append(i)

    drug_cache = {}
    for g in groups:
        key = (g["drug"], float(g["dose"]))
        if key in drug_cache:
            continue
        d_t = torch.tensor([d2i[g["drug"]]], dtype=torch.long, device=device)
        ds_t = torch.tensor([float(g["dose"])], dtype=torch.float32, device=device)
        h_d = model.encode_drug(d_t, ds_t, struct_only=False)
        d_sh = model.shared_head(h_d)
        a_dr = (
            model.compute_drug_manifold_alpha(d_t)
            if respect_drug_alpha
            else torch.ones((1, 1), device=device, dtype=torch.float32)
        )
        drug_cache[key] = (h_d, d_sh, a_dr)

    for ct, g_idxs in by_ct.items():
        cp = ctrl_pools[ct]
        FM_c = torch.from_numpy(cp["FM"]).to(device)
        mu0 = torch.from_numpy(cp["mean"]).to(device).unsqueeze(0)
        N_c = FM_c.shape[0]
        e0_n = F.normalize(FM_c, p=2, dim=-1)
        h_c = model.fm_encoder(e0_n)
        gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
        tg = 0.5 * torch.tanh(gamma)
        tb = 0.5 * torch.tanh(beta)

        doses_base = {}
        if model.use_fingerprints:
            for gi in g_idxs:
                ds = float(groups[gi]["dose"])
                if ds not in doses_base:
                    df = torch.log1p(torch.full((N_c, 1), max(ds, 0.0), device=device, dtype=torch.float32))
                    doses_base[ds] = model.cell_base_head(torch.cat([h_c, df], dim=-1)).mean(dim=0, keepdim=True)

        B_tot = len(g_idxs)
        G = mu0.shape[1]
        H = h_c.shape[1]
        mu_true_ct = np.stack([groups[gi]["y_true_mean"] for gi in g_idxs], axis=0).astype(np.float32)
        de_list = [groups[gi]["idx_de"] for gi in g_idxs]
        drug_chunk = max(1, min(16, 6400 // max(N_c, 1)))

        for k_i, a_val in enumerate(grid_alphas):
            a_f = float(a_val)
            mu_hat_ct = np.empty((B_tot, G), dtype=np.float32)
            for st in range(0, B_tot, drug_chunk):
                ed = min(st + drug_chunk, B_tot)
                sub_g = g_idxs[st:ed]
                Bd = len(sub_g)
                h_d_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][0] for gi in sub_g], dim=0)
                d_sh_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][1] for gi in sub_g], dim=0)
                a_dr_b = torch.cat([drug_cache[(groups[gi]["drug"], float(groups[gi]["dose"]))][2] for gi in sub_g], dim=0)
                a_j = (a_f * a_dr_b).unsqueeze(1)
                h_int = (1.0 + a_j * tg.unsqueeze(0)) * h_d_b.unsqueeze(1) + a_j * tb.unsqueeze(0)
                d_spec = model.spec_head(h_int.reshape(Bd * N_c, H)).reshape(Bd, N_c, G).mean(dim=1)
                delta = d_sh_b + (a_f * a_dr_b) * d_spec
                if model.use_fingerprints:
                    d_cb = torch.cat([doses_base[float(groups[gi]["dose"])] for gi in sub_g], dim=0)
                    delta = delta + a_f * d_cb
                mu_hat_ct[st:ed] = F.relu(mu0 + delta).cpu().numpy()

            diff2 = (mu_hat_ct - mu_true_ct) ** 2
            mse_all_ct = diff2.mean(axis=1)
            mse_top500_ct = diff2[:, top500_idx].mean(axis=1)
            for li, gi in enumerate(g_idxs):
                mse_all[gi, k_i] = mse_all_ct[li]
                mse_top500[gi, k_i] = mse_top500_ct[li]
                mse_de[gi, k_i] = float(diff2[li, de_list[li]].mean())

    return {
        "grid_alphas": grid_alphas.astype(np.float32),
        "mse_de": mse_de,
        "mse_top500": mse_top500,
        "mse_all": mse_all,
    }


def _pack_geom_for_panels(
    q_ref: np.ndarray,
    q_full: np.ndarray,
    mu_true: np.ndarray,
    idx_de50: np.ndarray,
    top500_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    N_g = len(mu_true)
    r_true_all = mu_true - q_ref
    r_hat_all = q_full - q_ref

    g_all = compute_group_geometry(r_hat_all, r_true_all)
    g_500 = compute_group_geometry(r_hat_all[:, top500_idx], r_true_all[:, top500_idx])

    de_keys = list(g_all.keys())
    g_de = {k: np.zeros(N_g, dtype=np.bool_ if g_all[k].dtype == np.bool_ else np.float64) for k in de_keys}
    for i in range(N_g):
        de = idx_de50[i]
        de = de[de >= 0]
        gi = compute_group_geometry(r_hat_all[i, de], r_true_all[i, de])
        for k in de_keys:
            g_de[k][i] = gi[k][0]

    out = {}
    for prefix, gd in (("de50", g_de), ("top500", g_500), ("all", g_all)):
        for k, v in gd.items():
            out[f"{prefix}_{k}"] = v
    return out


def extract_with_loaded_adata(
    adata,
    cfg,
    d2i_data: Dict[str, int],
    drug_emb_data: torch.Tensor,
    drug_fp_data: torch.Tensor,
    dataset: str,
    split_key: str,
    seed: int,
    device: torch.device,
    eval_split: str = "ood",
    ensemble_seeds: Optional[Sequence[int]] = None,
    compute_film_grid: bool = True,
    save_vectors: bool = True,
    overwrite: bool = False,
) -> Path:
    cache_dir = OUT_CACHE_ROOT / f"{dataset}_{split_key}_s{seed}"
    if (not overwrite) and (cache_dir / "meta.json").exists() and (cache_dir / "features.parquet").exists():
        print(f"[cached] {cache_dir}", flush=True)
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    train_rows, split_info = contract(adata, cfg, dataset, split_key, seed)
    prep = prepare_strict_train_and_eval_fast(adata, cfg, split_key, train_rows, eval_split=eval_split, seed=seed)
    top500_idx = prep["top500_idx"]
    ctrl_pools = prep["ev_ctrl_pools"]
    groups = prep["eval_groups"]
    N_g = len(groups)
    G = adata.n_vars

    cp_path = RESULTS / "celldrift" / f"celldrift_{dataset}_{split_key}_s{seed}.pt"
    if not cp_path.exists():
        alt_cp = ROOT / "outputs" / "section7_reliability" / "checkpoints" / f"celldrift_{dataset}_{split_key}_s{seed}.pt"
        if alt_cp.exists():
            cp_path = alt_cp
        else:
            raise FileNotFoundError(f"Missing checkpoint: {cp_path}")
    model, extra = CellDriftModel.from_checkpoint(str(cp_path), map_location=str(device))
    verify(split_info, extra["split_info"])
    model = model.to(device).eval()
    d2i = extra["drug_to_idx"]

    # Batched GPU inference for primary model
    d_sh_s, d_sh_1, d_ug, d_og, a_orig_m, a_drug_m = compute_batched_strict_components(
        model, d2i, ctrl_pools, groups, device, respect_drug_alpha=True
    )

    # Batched GPU inference for sibling seeds (multi-seed ensemble disagreement)
    sib_sh_s, sib_ug, used_ens = [], [], [int(seed)]
    if ensemble_seeds:
        for es in ensemble_seeds:
            if int(es) == int(seed):
                continue
            sp_p = RESULTS / "celldrift" / f"celldrift_{dataset}_{split_key}_s{es}.pt"
            if sp_p.exists():
                m_s, ex_s = CellDriftModel.from_checkpoint(str(sp_p), map_location=str(device))
                if ex_s["split_info"]["split_sha256"] != split_info["split_sha256"]:
                    raise ValueError(f"Sibling seed {es} split_sha256 mismatch!")
                m_s = m_s.to(device).eval()
                s_sh, _, s_ug, _, _, _ = compute_batched_strict_components(
                    m_s, ex_s["drug_to_idx"], ctrl_pools, groups, device, respect_drug_alpha=True
                )
                sib_sh_s.append(s_sh)
                sib_ug.append(s_ug)
                used_ens.append(int(es))
                del m_s

    # Fit strict train-only ReliabilityFeatureExtractor
    ext = ReliabilityFeatureExtractor(seed=seed).fit(
        train_ctrl_pools=prep["tr_ctrl_pools"],
        pca_fit_X=prep["pca_fit_X"],
        train_drug_deltas_by_drug=prep["deltas_by_drug"],
        d2i=d2i_data,
        drug_fp_mat=drug_fp_data.numpy(),
        drug_rdkit_mat=drug_emb_data.numpy(),
        train_drug_names=sorted(prep["seen_train_drugs"]),
        train_top500_idx=top500_idx,
    )
    ctx_feats_map = {ct: ext.extract_context_features(cp["X"], cp["FM"]) for ct, cp in ctrl_pools.items()}

    # Metadata & MOA
    obs = adata.obs
    meta_cols = [c for c in ("cell_line", "organ", "plate_num", "plate") if c in obs.columns]
    ct_meta = obs.drop_duplicates(subset=[cfg.celltype_key]).set_index(cfg.celltype_key)[meta_cols].to_dict("index")
    unseen_organs = FIVE_ORGAN_FOLDS.get(split_key, set()) if dataset.startswith("tahoe") else set()
    if dataset == "tahoe_crossplate":
        if "dual_f2" in split_key:
            unseen_organs = {"Pancreas", "Liver"}
        elif "newdrug" in split_key:
            unseen_organs = set()
    moa_map: Dict[str, Tuple[str, str]] = {}
    moa_path = ROOT / "data" / "tahoe100m" / "metadata" / "drug_metadata.parquet"
    if dataset.startswith("tahoe") and moa_path.exists():
        dm = pd.read_parquet(moa_path)
        for _, r in dm.iterrows():
            moa_map[str(r["drug"])] = (str(r.get("moa-broad", "unknown")), str(r.get("moa-fine", "unknown")))

    mu_ctrl = np.zeros((N_g, G), dtype=np.float32)
    mu_true = np.zeros((N_g, G), dtype=np.float32)
    q_exact_add = np.zeros((N_g, G), dtype=np.float32)
    q_clip_add = np.zeros((N_g, G), dtype=np.float32)
    idx_de50 = np.full((N_g, 50), -1, dtype=np.int32)

    for i, g in enumerate(groups):
        ct = g["cell_type"]
        m0 = ctrl_pools[ct]["mean"].astype(np.float32)
        mu_ctrl[i] = m0
        mu_true[i] = g["y_true_mean"].astype(np.float32)
        de = g["idx_de"]
        idx_de50[i, : min(len(de), 50)] = de[: min(len(de), 50)]
        sd = prep["train_drug_deltas"].get(g["additive_key"], None)
        if sd is not None:
            q_exact_add[i] = np.maximum(m0 + sd, 0.0)
            q_clip_add[i] = np.maximum(ctrl_pools[ct]["X"] + sd[None, :], 0.0).mean(axis=0).astype(np.float32)
        else:
            q_exact_add[i] = m0
            q_clip_add[i] = m0

    q_shared_strict = np.maximum(mu_ctrl + d_sh_s, 0.0)
    q_shared_stage1 = np.maximum(mu_ctrl + d_sh_1, 0.0)
    q_full_ungated = np.maximum(mu_ctrl + d_ug, 0.0)
    q_orig_gated = np.maximum(mu_ctrl + d_og, 0.0)

    # Precompute sibling r_hats if available
    sib_rB = [np.maximum(mu_ctrl + su, 0.0) - np.maximum(mu_ctrl + ss, 0.0) for ss, su in zip(sib_sh_s, sib_ug)]
    sib_rA = [np.maximum(mu_ctrl + su, 0.0) - q_exact_add for su in sib_ug]

    drug_feat_cache: Dict[Tuple[str, float], Dict[str, float]] = {}
    feat_rows = []
    for i, g in enumerate(groups):
        ct = g["cell_type"]
        dr = g["drug"]
        ds = float(g["dose"])
        m0 = mu_ctrl[i]
        dk = (dr, ds)
        if dk not in drug_feat_cache:
            drug_feat_cache[dk] = ext.extract_drug_features(dr, ds)

        srB = [q_full_ungated[i] - q_shared_strict[i]] + [x[i] for x in sib_rB] if sib_rB else None
        srA = [q_full_ungated[i] - q_exact_add[i]] + [x[i] for x in sib_rA] if sib_rA else None
        pfeat_B = ext.extract_prediction_features(q_shared_strict[i] - m0, q_full_ungated[i] - m0, q_full_ungated[i] - q_shared_strict[i], seed_r_hats=srB)
        pfeat_A = ext.extract_prediction_features(q_exact_add[i] - m0, q_full_ungated[i] - m0, q_full_ungated[i] - q_exact_add[i], seed_r_hats=srA)

        mi = ct_meta.get(ct, {})
        organ = str(mi.get("organ", "NA"))
        cell_line = str(mi.get("cell_line", ct))
        plate_num = int(mi["plate_num"]) if "plate_num" in mi and pd.notna(mi["plate_num"]) else -1
        is_unseen_organ = bool(organ in unseen_organs) if unseen_organs else (ct not in prep["seen_train_cts"])
        ct_tag = "seen_ct" if ct in prep["seen_train_cts"] else "unseen_ct"
        dr_tag = "seen_drug" if dr in prep["seen_train_drugs"] else "unseen_drug"
        moa_b, moa_f = moa_map.get(dr, ("unknown", "unknown"))

        row = {
            "group_idx": i,
            "comb": g["comb"],
            "cell_type": ct,
            "cell_line": cell_line,
            "organ": organ,
            "plate_num": plate_num,
            "is_unseen_organ": is_unseen_organ,
            "drug": dr,
            "dose": ds,
            "drug_dose": f"{dr}__{ds:g}",
            "regime": f"{ct_tag}_{dr_tag}",
            "moa_broad": moa_b,
            "moa_fine": moa_f,
            "n_treated": g["n_treated"],
            "n_ctrl": int(len(ctrl_pools[ct]["X"])),
            "alpha_orig_model": float(a_orig_m[i]),
            "alpha_drug_model": float(a_drug_m[i]),
        }
        row.update(ctx_feats_map[ct])
        row.update(drug_feat_cache[dk])
        row.update(pfeat_B)
        for pk, pv in pfeat_A.items():
            row[f"refA_{pk}"] = pv
        feat_rows.append(row)

    geom_A = _pack_geom_for_panels(q_exact_add, q_full_ungated, mu_true, idx_de50, top500_idx)
    geom_B = _pack_geom_for_panels(q_shared_strict, q_full_ungated, mu_true, idx_de50, top500_idx)
    geom_B1 = _pack_geom_for_panels(q_shared_stage1, q_full_ungated, mu_true, idx_de50, top500_idx)

    orig_mse_de = np.zeros(N_g, dtype=np.float64)
    orig_mse_top500 = np.mean((q_orig_gated[:, top500_idx] - mu_true[:, top500_idx]) ** 2, axis=1)
    orig_mse_all = np.mean((q_orig_gated - mu_true) ** 2, axis=1)
    clip_mse_de = np.zeros(N_g, dtype=np.float64)
    clip_mse_all = np.mean((q_clip_add - mu_true) ** 2, axis=1)
    s1_vs_strict_l2 = np.sqrt(np.mean((q_shared_strict - q_shared_stage1) ** 2, axis=1))
    for i in range(N_g):
        de = idx_de50[i]
        de = de[de >= 0]
        orig_mse_de[i] = float(np.mean((q_orig_gated[i, de] - mu_true[i, de]) ** 2))
        clip_mse_de[i] = float(np.mean((q_clip_add[i, de] - mu_true[i, de]) ** 2))

    df_feat = pd.DataFrame(feat_rows)
    df_feat["orig_gated_mse_de50"] = orig_mse_de
    df_feat["orig_gated_mse_top500"] = orig_mse_top500
    df_feat["orig_gated_mse_all"] = orig_mse_all
    df_feat["clip_add_mse_de50"] = clip_mse_de
    df_feat["clip_add_mse_all"] = clip_mse_all
    df_feat["stage1_vs_strict_shared_rmse"] = s1_vs_strict_l2

    for tag, gd in (("refA", geom_A), ("refB", geom_B), ("refB1", geom_B1)):
        for pan in ("de50", "top500", "all"):
            for k in ("e_rr", "e_hh", "e_hr", "mse_ref", "mse_full", "mse_oracle", "excess_mse", "alignment", "rel_mag", "alpha_oracle", "shrink_gain", "neg_transfer", "over_corr", "pos_align_overcorr"):
                df_feat[f"{tag}_{pan}_{k}"] = gd[f"{pan}_{k}"]

    df_feat.to_parquet(cache_dir / "features.parquet", index=False)
    np.savez_compressed(cache_dir / "geom_refA_exact_add.npz", **geom_A)
    np.savez_compressed(cache_dir / "geom_refB_strict_shared.npz", **geom_B)
    np.savez_compressed(cache_dir / "geom_refB_stage1_shared.npz", **geom_B1)

    if save_vectors:
        np.savez(
            cache_dir / "vectors.npz",
            mu_ctrl=mu_ctrl,
            mu_true=mu_true,
            q_exact_add=q_exact_add,
            q_clip_add=q_clip_add,
            q_shared_strict=q_shared_strict,
            q_shared_stage1=q_shared_stage1,
            q_full_ungated=q_full_ungated,
            q_orig_gated=q_orig_gated,
            idx_de50=idx_de50,
            idx_train_top500=top500_idx,
            pca_basis_128=ext.basis_128,
        )

    if compute_film_grid:
        grid_a = np.linspace(0.0, 1.0, 21, dtype=np.float32)
        film_g = compute_internal_film_grid_fast(
            model, d2i, ctrl_pools, groups, top500_idx, device, grid_a, respect_drug_alpha=True
        )
        np.savez_compressed(cache_dir / "internal_film_grid.npz", **film_g)

    meta = {
        "dataset": dataset,
        "split": split_key,
        "seed": int(seed),
        "eval_split": eval_split,
        "ckpt_path": str(cp_path),
        "ensemble_seeds": used_ens,
        "split_info": split_info,
        "n_groups": N_g,
        "n_genes": G,
        "n_contexts": int(df_feat["cell_type"].nunique()),
        "n_drugs": int(df_feat["drug"].nunique()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "stage1_vs_strict_shared_mean_rmse": float(s1_vs_strict_l2.mean()),
        "orig_gated_anchor_mse_de50": float(orig_mse_de.mean()),
        "strict_shared_mse_de50": float(geom_B["de50_mse_ref"].mean()),
        "stage1_shared_mse_de50": float(geom_B1["de50_mse_ref"].mean()),
        "ungated_mse_de50": float(geom_B["de50_mse_full"].mean()),
        "exact_add_mse_de50": float(geom_A["de50_mse_ref"].mean()),
        "clip_add_mse_de50": float(clip_mse_de.mean()),
    }
    with open(cache_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[extracted] {dataset}:{split_key} s{seed} ({N_g} groups) in {meta['elapsed_sec']}s | "
        f"ExactAdd={meta['exact_add_mse_de50']:.5f} StrictSh={meta['strict_shared_mse_de50']:.5f} "
        f"Stage1Sh={meta['stage1_shared_mse_de50']:.5f} Ung={meta['ungated_mse_de50']:.5f} "
        f"OrigGate={meta['orig_gated_anchor_mse_de50']:.5f} | s1_vs_strict_rmse={meta['stage1_vs_strict_shared_mean_rmse']:.5f}",
        flush=True,
    )
    return cache_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_PRESETS.keys()))
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1327])
    ap.add_argument("--ensemble-seeds", nargs="*", type=int, default=[1327, 42, 2025])
    ap.add_argument("--eval-split", default="ood", choices=["iid", "ood"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-film-grid", action="store_true")
    ap.add_argument("--no-vectors", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = DATASET_PRESETS[args.dataset]
    h5_p, emb_p = resolve_data_paths(args.dataset)
    adata, d2i_data, drug_emb_data = load_dataset_and_drugs(
        h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    drug_fp_data = build_drug_fingerprints(adata, d2i_data, cfg, radius=2, n_bits=1024, include_fcfp=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for sp_key in args.splits:
        for sd in args.seeds:
            extract_with_loaded_adata(
                adata, cfg, d2i_data, drug_emb_data, drug_fp_data,
                dataset=args.dataset, split_key=sp_key, seed=sd, device=device,
                eval_split=args.eval_split, ensemble_seeds=args.ensemble_seeds,
                compute_film_grid=(not args.no_film_grid),
                save_vectors=(not args.no_vectors),
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
