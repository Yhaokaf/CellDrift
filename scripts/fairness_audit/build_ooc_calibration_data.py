#!/usr/bin/env python3
"""Phase 3: Strict Nested Leave-One-Context-Out (LOCO) Out-of-Context Calibration Builder.

Zero-leakage protocol (Section 6.1):
  1. Strictly computes `outer_train_rows` via `protocol.contract()` and NEVER touches outer `ood`
     or outer `test` cells anywhere in inner splitting, PCA fitting, centroid estimation, drug
     statistics, feature scaling, or inner model training.
  2. Partitions outer-train contexts (organs on Tahoe; cell types on SciPlex3/NeurIPS; donors on
     GBM) into K disjoint inner folds (and for `tahoe_crossplate`, simultaneously holds out inner
     drugs to simulate unseen-drug and dual-OOD regimes!).
  3. For each inner fold k, additionally holds out a small stratified subset of treated (context,
     drug) pairs inside the inner-seen contexts (`inner_seen_heldout`) so the calibration set spans
     BOTH near-manifold (seen context) and far-manifold (unseen context) out-of-sample predictions!
  4. For each inner fold k, trains an independent inner CellDriftModel strictly on `inner_train`,
     fits an independent `ReliabilityFeatureExtractor` strictly on `inner_train`, and collects
     out-of-context predictions, leak-free features, exact Output-Space risk sufficient statistics
     (on inner DE50, inner Train-Top500, and All-Genes), and 21-node Version-II Internal FiLM curves.
  5. Merges all K folds into a single resumable calibration parquet + npz bundle with split-hash
     provenance and explicit non-leakage assertions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "scripts" / "baseline"
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import (  # noqa: E402
    CellDriftModel,
    CellDriftTrainer,
    DATASET_PRESETS,
    TrainConfig,
    build_drug_fingerprints,
    load_dataset_and_drugs,
)
from celldrift.reliability import (  # noqa: E402
    ReliabilityFeatureExtractor,
    compute_group_geometry,
    encode_strict_components,
)
from celldrift.utils import set_seed  # noqa: E402
from common import dense_slice, resolve_data_paths  # noqa: E402
from extract_reliability_features import compute_batched_strict_components, fast_sparse_group_means  # noqa: E402
from protocol import contract  # noqa: E402

OOC_OUT_ROOT = ROOT / "outputs" / "section7_reliability" / "ooc_calibration"


class InnerFoldSampler:
    """Exact replica of StrictZeroShotSampler restricted strictly to an inner training subset."""

    def __init__(
        self,
        adata,
        cfg,
        d2i: Dict[str, int],
        inner_train_ctrl_rows: np.ndarray,
        inner_train_trt_rows: np.ndarray,
        seed: int = 1327,
    ):
        self.rng = np.random.default_rng(seed)
        X_csr = adata.X.tocsr() if sp.issparse(adata.X) else adata.X
        FM_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
        obs = adata.obs
        var_names = adata.var_names
        de_genes = adata.uns[cfg.degs_key]
        G = adata.shape[1]

        ct_vals = obs[cfg.celltype_key].astype(str).to_numpy()
        pc_vals = obs[cfg.pc_cov].astype(str).to_numpy()
        comb_vals = obs[cfg.pert_category].astype(str).to_numpy()
        drug_vals = obs[cfg.perturbation_key].astype(str).to_numpy()
        dose_vals = obs[cfg.dose_key].to_numpy(dtype=np.float64)

        self.ctrl_pools: Dict[str, Dict] = {}
        for pc in sorted(np.unique(pc_vals[inner_train_ctrl_rows])):
            pos = inner_train_ctrl_rows[pc_vals[inner_train_ctrl_rows] == pc]
            if len(pos) < 5:
                continue
            Xc = dense_slice(X_csr, pos)
            self.ctrl_pools[pc] = {
                "X": Xc,
                "FM": FM_all[pos].copy(),
                "mean": Xc.mean(axis=0),
                "cell_type": str(ct_vals[pos[0]]),
            }

        # Fast contiguous CSR extraction (avoids 25,000 individual fancy CSR slices!)
        df_tr = pd.DataFrame({
            "pc": pc_vals[inner_train_trt_rows],
            "comb": comb_vals[inner_train_trt_rows],
            "pos": inner_train_trt_rows,
        })
        df_tr = df_tr[df_tr["pc"].isin(self.ctrl_pools)].sort_values(["pc", "comb"], kind="mergesort").reset_index(drop=True)
        X_sub = X_csr[df_tr["pos"].to_numpy()] if sp.issparse(X_csr) else X_csr[df_tr["pos"].to_numpy()]
        var_to_idx = {str(v): i for i, v in enumerate(var_names)}

        self.groups: List[Dict] = []
        deg_cache: Dict[str, np.ndarray] = {}
        sig_energies: List[float] = []
        pc_arr = df_tr["pc"].to_numpy()
        comb_arr = df_tr["comb"].to_numpy()
        pos_arr = df_tr["pos"].to_numpy()
        n_rows = len(df_tr)
        st_i = 0
        while st_i < n_rows:
            ed_i = st_i + 1
            pc_c, cb_c = pc_arr[st_i], comb_arr[st_i]
            while ed_i < n_rows and pc_arr[ed_i] == pc_c and comb_arr[ed_i] == cb_c:
                ed_i += 1
            if (ed_i - st_i) >= 5 and cb_c in de_genes:
                if cb_c not in deg_cache:
                    deg_cache[cb_c] = np.array(sorted([var_to_idx[g] for g in de_genes[cb_c] if g in var_to_idx]), dtype=np.int64)
                idx_de = deg_cache[cb_c]
                p0 = pos_arr[st_i]
                drug = str(drug_vals[p0])
                if len(idx_de) >= 2 and drug in d2i:
                    dose = float(dose_vals[p0])
                    Xt = X_sub[st_i:ed_i].toarray().astype(np.float32) if sp.issparse(X_sub) else np.asarray(X_sub[st_i:ed_i], dtype=np.float32)
                    mt = Xt.mean(axis=0)
                    mc = self.ctrl_pools[pc_c]["mean"]
                    diff_sq = (mt - mc) ** 2
                    sig_energies.append(0.5 * float(diff_sq.mean()) + 0.5 * float(diff_sq[idx_de].mean()))
                    self.groups.append({
                        "pc": pc_c,
                        "drug": drug,
                        "drug_idx": int(d2i[drug]),
                        "dose": dose,
                        "idx_de": idx_de,
                        "X": Xt,
                        "mean": mt,
                        "is_ctrl": False,
                    })
            st_i = ed_i

        self.auto_tau0 = float(np.median(sig_energies)) if sig_energies else 0.1
        ctrl_idx = int(d2i[cfg.ctrl_drug_name])
        ctrl_dose = float(dose_vals[inner_train_ctrl_rows[0]]) if len(inner_train_ctrl_rows) > 0 else 0.0
        for pc, cp in self.ctrl_pools.items():
            if len(cp["X"]) >= 10:
                self.groups.append({
                    "pc": pc,
                    "drug": cfg.ctrl_drug_name,
                    "drug_idx": ctrl_idx,
                    "dose": ctrl_dose,
                    "idx_de": np.arange(min(50, G)),
                    "X": cp["X"],
                    "mean": cp["mean"],
                    "is_ctrl": True,
                })

    def sample_batch(
        self,
        n_groups: int = 8,
        cells_per_group: int = 24,
        do_ot_coupling: bool = True,
        device: torch.device = torch.device("cuda"),
    ) -> List[Dict[str, torch.Tensor]]:
        chosen = self.rng.choice(len(self.groups), size=n_groups, replace=(len(self.groups) < n_groups))
        batch_list = []
        for gi in chosen:
            g = self.groups[gi]
            cp = self.ctrl_pools[g["pc"]]
            idx_t = self.rng.choice(len(g["X"]), size=cells_per_group, replace=(len(g["X"]) < cells_per_group))
            idx_c = self.rng.choice(len(cp["X"]), size=cells_per_group, replace=(len(cp["X"]) < cells_per_group))
            x0 = cp["X"][idx_c]
            e0 = cp["FM"][idx_c]
            x1 = g["X"][idx_t]
            if do_ot_coupling and (not g["is_ctrl"]):
                x0_sq = np.sum(x0 * x0, axis=1, keepdims=True)
                x1_sq = np.sum(x1 * x1, axis=1, keepdims=True).T
                cost = np.maximum(x0_sq + x1_sq - 2.0 * (x0 @ x1.T), 0.0)
                _, col_ind = linear_sum_assignment(cost)
                x1 = x1[col_ind]
            batch_list.append({
                "x0": torch.from_numpy(x0).to(device),
                "e0": torch.from_numpy(e0).to(device),
                "x1": torch.from_numpy(x1).to(device),
                "mu_true": torch.from_numpy(g["mean"]).to(device),
                "mu_ctrl": torch.from_numpy(cp["mean"]).to(device),
                "drug_idx": torch.full((cells_per_group,), g["drug_idx"], dtype=torch.long, device=device),
                "dose": torch.full((cells_per_group,), g["dose"], dtype=torch.float32, device=device),
                "is_ctrl": torch.full((cells_per_group,), 1 if g["is_ctrl"] else 0, dtype=torch.long, device=device),
                "idx_de": torch.from_numpy(g["idx_de"]).long().to(device),
                "is_ctrl_flag": g["is_ctrl"],
            })
        return batch_list


def make_inner_fold_plan(
    adata,
    cfg,
    outer_train_rows: np.ndarray,
    dataset: str,
    outer_split: str,
    n_folds: int,
    seed: int,
) -> Dict:
    """Deterministically partition outer-train contexts (and drugs for crossplate) into K inner folds."""
    obs = adata.obs
    ctrl_all = obs[cfg.control_key].to_numpy() == 1
    tr_trt = outer_train_rows[~ctrl_all[outer_train_rows]]
    has_organ = ("organ" in obs.columns) and dataset.startswith("tahoe")

    # Group by organ on Tahoe, else by celltype_key (cell_type / donor)
    group_col = "organ" if has_organ else cfg.celltype_key
    uniq_units = sorted(obs[group_col].astype(str).iloc[tr_trt].unique().tolist())
    k_eff = min(int(n_folds), len(uniq_units))
    rng = np.random.default_rng(seed + 7919)

    # Sort units by size descending and greedy-balance across K folds for stable calibration sizes
    counts = obs[group_col].astype(str).iloc[tr_trt].value_counts().to_dict()
    units_sorted = sorted(uniq_units, key=lambda u: (-counts.get(u, 0), u))
    fold_units: List[List[str]] = [[] for _ in range(k_eff)]
    fold_sizes = [0] * k_eff
    for u in units_sorted:
        j = int(np.argmin(fold_sizes))
        fold_units[j].append(u)
        fold_sizes[j] += int(counts.get(u, 0))

    # For tahoe_crossplate splits with unseen drugs, also partition outer-train drugs across the K folds!
    holdout_drugs_by_fold: List[List[str]] = [[] for _ in range(k_eff)]
    if dataset == "tahoe_crossplate":
        tr_drugs = sorted(obs[cfg.perturbation_key].astype(str).iloc[tr_trt].unique().tolist())
        perm_dr = list(rng.permutation(tr_drugs))
        for idx_d, dr in enumerate(perm_dr):
            holdout_drugs_by_fold[idx_d % k_eff].append(str(dr))

    return {
        "group_col": group_col,
        "n_folds": k_eff,
        "fold_units": [sorted(u) for u in fold_units],
        "fold_drugs": [sorted(d) for d in holdout_drugs_by_fold],
        "all_outer_train_units": uniq_units,
    }


@torch.no_grad()
def _compute_inner_film_grid(
    model: CellDriftModel,
    d2i: Dict[str, int],
    val_ctrl_pools: Dict[str, Dict],
    val_groups: List[Dict],
    top500_idx: np.ndarray,
    device: torch.device,
    grid_alphas: np.ndarray,
) -> Dict[str, np.ndarray]:
    N_g = len(val_groups)
    K = len(grid_alphas)
    mse_de = np.zeros((N_g, K), dtype=np.float32)
    mse_top500 = np.zeros((N_g, K), dtype=np.float32)
    mse_all = np.zeros((N_g, K), dtype=np.float32)

    by_ct: Dict[str, List[int]] = {}
    for i, g in enumerate(val_groups):
        by_ct.setdefault(g["cell_type"], []).append(i)

    drug_cache = {}
    for g in val_groups:
        key = (g["drug"], float(g["dose"]))
        if key in drug_cache:
            continue
        d_t = torch.tensor([d2i[g["drug"]]], dtype=torch.long, device=device)
        ds_t = torch.tensor([float(g["dose"])], dtype=torch.float32, device=device)
        h_d = model.encode_drug(d_t, ds_t, struct_only=False)
        d_sh = model.shared_head(h_d)
        a_dr = model.compute_drug_manifold_alpha(d_t)
        drug_cache[key] = (h_d, d_sh, a_dr)

    for ct, g_idxs in by_ct.items():
        cp = val_ctrl_pools[ct]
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
                ds = float(val_groups[gi]["dose"])
                if ds not in doses_base:
                    df = torch.log1p(torch.full((N_c, 1), max(ds, 0.0), device=device, dtype=torch.float32))
                    doses_base[ds] = model.cell_base_head(torch.cat([h_c, df], dim=-1)).mean(dim=0, keepdim=True)

        B_tot = len(g_idxs)
        G = mu0.shape[1]
        H = h_c.shape[1]
        mu_true_ct = np.stack([val_groups[gi]["y_true_mean"] for gi in g_idxs], axis=0).astype(np.float32)
        de_list = [val_groups[gi]["idx_de"] for gi in g_idxs]
        drug_chunk = max(1, min(16, 6400 // max(N_c, 1)))

        for k_i, a_val in enumerate(grid_alphas):
            a_f = float(a_val)
            mu_hat_ct = np.empty((B_tot, G), dtype=np.float32)
            for st in range(0, B_tot, drug_chunk):
                ed = min(st + drug_chunk, B_tot)
                sub_g = g_idxs[st:ed]
                Bd = len(sub_g)
                h_d_b = torch.cat([drug_cache[(val_groups[gi]["drug"], float(val_groups[gi]["dose"]))][0] for gi in sub_g], dim=0)
                d_sh_b = torch.cat([drug_cache[(val_groups[gi]["drug"], float(val_groups[gi]["dose"]))][1] for gi in sub_g], dim=0)
                a_dr_b = torch.cat([drug_cache[(val_groups[gi]["drug"], float(val_groups[gi]["dose"]))][2] for gi in sub_g], dim=0)
                a_j = (a_f * a_dr_b).unsqueeze(1)
                h_int = (1.0 + a_j * tg.unsqueeze(0)) * h_d_b.unsqueeze(1) + a_j * tb.unsqueeze(0)
                d_spec = model.spec_head(h_int.reshape(Bd * N_c, H)).reshape(Bd, N_c, G).mean(dim=1)
                delta = d_sh_b + (a_f * a_dr_b) * d_spec
                if model.use_fingerprints:
                    d_cb = torch.cat([doses_base[float(val_groups[gi]["dose"])] for gi in sub_g], dim=0)
                    delta = delta + a_f * d_cb
                mu_hat_ct[st:ed] = F.relu(mu0 + delta).cpu().numpy()

            diff2 = (mu_hat_ct - mu_true_ct) ** 2
            mse_all_ct = diff2.mean(axis=1)
            mse_top500_ct = diff2[:, top500_idx].mean(axis=1)
            for li, gi in enumerate(g_idxs):
                mse_all[gi, k_i] = mse_all_ct[li]
                mse_top500[gi, k_i] = mse_top500_ct[li]
                mse_de[gi, k_i] = float(diff2[li, de_list[li]].mean())

    return {"grid_alphas": grid_alphas.astype(np.float32), "mse_de": mse_de, "mse_top500": mse_top500, "mse_all": mse_all}


def run_inner_fold(
    adata,
    cfg,
    d2i: Dict[str, int],
    drug_emb: torch.Tensor,
    drug_fp: torch.Tensor,
    outer_train_rows: np.ndarray,
    outer_split_info: Dict,
    plan: Dict,
    fold_idx: int,
    dataset: str,
    outer_split: str,
    seed: int,
    device: torch.device,
    out_root: Path,
    seen_holdout_frac: float = 0.15,
    overwrite: bool = False,
) -> Path:
    fold_dir = out_root / f"fold_{fold_idx}"
    parquet_p = fold_dir / "cal_fold.parquet"
    grid_p = fold_dir / "internal_film_grid.npz"
    ckpt_p = fold_dir / "inner_model.pt"
    if (not overwrite) and parquet_p.exists() and grid_p.exists():
        print(f"  [cached inner fold {fold_idx}] {fold_dir}", flush=True)
        return fold_dir
    fold_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    obs = adata.obs
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    FM_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
    ctrl_all = obs[cfg.control_key].to_numpy() == 1
    ct_all = obs[cfg.celltype_key].astype(str).to_numpy()
    comb_all = obs[cfg.pert_category].astype(str).to_numpy()
    drug_all = obs[cfg.perturbation_key].astype(str).to_numpy()
    dose_all = obs[cfg.dose_key].to_numpy(dtype=np.float64)
    add_all = obs[cfg.additive_key].astype(str).to_numpy()
    unit_all = obs[plan["group_col"]].astype(str).to_numpy()

    val_units = set(plan["fold_units"][fold_idx])
    val_drugs = set(plan["fold_drugs"][fold_idx])

    # Hard non-leakage check: all rows strictly inside outer_train_rows
    outer_labels = obs[outer_split].astype(str).to_numpy()
    assert np.all(outer_labels[outer_train_rows] == "train"), "Outer train leakage detected!"
    assert not set(ct_all[outer_train_rows]).intersection(set(outer_split_info["held_out"])), "Outer OOD cell type leaked!"

    in_val_unit = np.isin(unit_all[outer_train_rows], list(val_units))
    is_ctrl_tr = ctrl_all[outer_train_rows]
    in_val_drug = (~is_ctrl_tr) & np.isin(drug_all[outer_train_rows], list(val_drugs)) if val_drugs else np.zeros(len(outer_train_rows), dtype=bool)

    # Inner-train controls: ALL controls from non-val units
    inner_train_ctrl_rows = outer_train_rows[(~in_val_unit) & is_ctrl_tr]
    inner_val_unseen_ctrl_rows = outer_train_rows[in_val_unit & is_ctrl_tr]

    # Partition treated rows in non-val units & non-val drugs into inner_train vs inner_seen_heldout (by group!)
    cand_seen_trt_rows = outer_train_rows[(~in_val_unit) & (~is_ctrl_tr) & (~in_val_drug)]
    seen_combs = sorted(np.unique(comb_all[cand_seen_trt_rows]).tolist())
    rng_sp = np.random.default_rng(seed * 100 + fold_idx + 17)
    n_hold = max(1, int(round(len(seen_combs) * seen_holdout_frac))) if (seen_holdout_frac > 0 and len(seen_combs) >= 10) else 0
    held_seen_combs = set(rng_sp.choice(seen_combs, size=n_hold, replace=False).tolist()) if n_hold > 0 else set()

    in_held_seen = np.isin(comb_all[cand_seen_trt_rows], list(held_seen_combs)) if held_seen_combs else np.zeros(len(cand_seen_trt_rows), dtype=bool)
    inner_train_trt_rows = cand_seen_trt_rows[~in_held_seen]
    inner_val_seen_trt_rows = cand_seen_trt_rows[in_held_seen]

    # Inner validation treated rows = (unseen units) U (unseen drugs) U (seen held-out groups)
    inner_val_unseen_trt_rows = outer_train_rows[(in_val_unit | in_val_drug) & (~is_ctrl_tr)]
    inner_val_trt_rows = np.concatenate([inner_val_unseen_trt_rows, inner_val_seen_trt_rows])
    inner_train_all_rows = np.concatenate([inner_train_ctrl_rows, inner_train_trt_rows])

    # Strict inner non-leakage assertion
    assert len(set(inner_train_trt_rows.tolist()) & set(inner_val_trt_rows.tolist())) == 0
    assert set(unit_all[inner_train_all_rows]).isdisjoint(val_units)
    if val_drugs:
        assert set(drug_all[inner_train_trt_rows]).isdisjoint(val_drugs)

    # 1. Fit inner centroids & inner PCA strictly on inner_train_all_rows
    set_seed(seed + fold_idx * 31)
    tr_ct_list = sorted(np.unique(ct_all[inner_train_ctrl_rows]).tolist())
    cents = []
    tr_ctrl_pools: Dict[str, Dict[str, np.ndarray]] = {}
    for ct in tr_ct_list:
        pos = inner_train_ctrl_rows[ct_all[inner_train_ctrl_rows] == ct]
        if len(pos) < 5:
            continue
        Xc = dense_slice(X_csr, pos)
        FMc = FM_all[pos].copy()
        tr_ctrl_pools[ct] = {"X": Xc, "FM": FMc, "mean": Xc.mean(axis=0)}
        c = FMc.mean(axis=0)
        cents.append(c / (np.linalg.norm(c) + 1e-8))
    inner_centroids = torch.tensor(np.stack(cents, axis=0), dtype=torch.float32)

    rng_pca = np.random.default_rng(seed + fold_idx)
    fit_pos = inner_train_all_rows if len(inner_train_all_rows) <= 30000 else rng_pca.choice(inner_train_all_rows, size=30000, replace=False)
    X_fit = dense_slice(X_csr, fit_pos)
    _, _, Vt = randomized_svd(X_fit - X_fit.mean(axis=0, keepdims=True), n_components=min(128, X_fit.shape[1], len(fit_pos) - 1), n_iter=4, random_state=seed + fold_idx)
    inner_pca_basis = torch.tensor(Vt.T.copy(), dtype=torch.float32)

    # 2. Inner train drug deltas via ONE fast sparse matmul (zero 30,000-loop CSR bottleneck!)
    df_itr = pd.DataFrame({
        "comb": comb_all[inner_train_trt_rows],
        "ct": ct_all[inner_train_trt_rows],
        "drug": drug_all[inner_train_trt_rows],
        "akey": add_all[inner_train_trt_rows],
        "pos": inner_train_trt_rows,
    })
    df_itr = df_itr[df_itr["ct"].isin(tr_ctrl_pools)].reset_index(drop=True)
    gk_itr = df_itr["comb"] + "\t" + df_itr["ct"]
    c_itr, u_itr = pd.factorize(gk_itr, sort=False)
    cnt_itr = np.bincount(c_itr, minlength=len(u_itr))
    keep_itr = (cnt_itr >= 5)[c_itr]
    df_itr_v = df_itr.loc[keep_itr].reset_index(drop=True)
    c_v, _ = pd.factorize(df_itr_v["comb"] + "\t" + df_itr_v["ct"], sort=False)
    n_ig = int(c_v.max()) + 1 if len(c_v) > 0 else 0
    im_means = fast_sparse_group_means(X_csr, df_itr_v["pos"].to_numpy(), c_v, n_ig) if n_ig > 0 else np.zeros((0, adata.n_vars), dtype=np.float32)
    f_idx = np.zeros(n_ig, dtype=np.int64)
    sg_i = np.zeros(n_ig, dtype=bool)
    for ri, cc in enumerate(c_v):
        if not sg_i[cc]:
            f_idx[cc] = ri
            sg_i[cc] = True
    ct_ig = df_itr_v["ct"].to_numpy()[f_idx]
    dr_ig = df_itr_v["drug"].to_numpy()[f_idx]
    ak_ig = df_itr_v["akey"].to_numpy()[f_idx]
    tr_deltas_by_drug: Dict[str, List[np.ndarray]] = {}
    tr_deltas_by_akey: Dict[str, List[np.ndarray]] = {}
    for gi in range(n_ig):
        dl = im_means[gi] - tr_ctrl_pools[ct_ig[gi]]["mean"]
        tr_deltas_by_drug.setdefault(str(dr_ig[gi]), []).append(dl)
        tr_deltas_by_akey.setdefault(str(ak_ig[gi]), []).append(dl)
    inner_add_mean = {k: np.mean(vs, axis=0).astype(np.float32) for k, vs in tr_deltas_by_akey.items()}
    inner_train_drugs = sorted(tr_deltas_by_drug.keys())
    inner_train_drug_ids = sorted(d2i[d] for d in inner_train_drugs if d in d2i)
    if inner_add_mean:
        sc_top = np.mean(np.stack(list(inner_add_mean.values()), axis=0) ** 2, axis=0)
        inner_top500 = np.argsort(-sc_top)[: min(500, len(sc_top))].astype(np.int32)
    else:
        inner_top500 = np.arange(min(500, adata.n_vars), dtype=np.int32)

    # 3. Train or load inner CellDriftModel (matching exact outer TrainConfig!)
    if ckpt_p.exists() and not overwrite:
        model, _ = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
        model = model.to(device).eval()
        train_sec = 0.0
    else:
        sampler = InnerFoldSampler(adata, cfg, d2i, inner_train_ctrl_rows, inner_train_trt_rows, seed=seed + fold_idx)
        is_large = len(sampler.groups) > 6000
        s1 = 800 if is_large else 500
        s2 = 3200 if is_large else 2500
        ng = 16 if is_large else 8
        model = CellDriftModel(
            num_genes=adata.n_vars,
            num_drugs=len(d2i),
            drug_emb_matrix=drug_emb,
            train_centroids=inner_centroids,
            pca_basis=inner_pca_basis,
            ood_tau=25.0,
            train_drug_ids=inner_train_drug_ids,
            drug_fp_matrix=drug_fp,
        ).to(device)
        trainer = CellDriftTrainer(model, cfg=TrainConfig(stage1_steps=s1, stage2_steps=s2, n_groups=ng), device=device)
        st = trainer.fit(sampler, run_label=f"InnerOOC[{dataset}:{outer_split} f{fold_idx}/{plan['n_folds']} s{seed}]")
        train_sec = float(st["train_elapsed_sec"])
        inner_hash = hashlib.sha256(inner_train_all_rows.astype("<i8").tobytes()).hexdigest()
        model.save_checkpoint(
            str(ckpt_p),
            extra={
                "outer_split_info": outer_split_info,
                "inner_fold": fold_idx,
                "val_units": sorted(val_units),
                "val_drugs": sorted(val_drugs),
                "inner_train_sha256": inner_hash,
                "train_elapsed_sec": train_sec,
            },
        )
        model.eval()

    # 4. Fit inner ReliabilityFeatureExtractor strictly on inner_train
    ext = ReliabilityFeatureExtractor(seed=seed + fold_idx).fit(
        train_ctrl_pools=tr_ctrl_pools,
        pca_fit_X=X_fit,
        train_drug_deltas_by_drug=tr_deltas_by_drug,
        d2i=d2i,
        drug_fp_mat=drug_fp.numpy(),
        drug_rdkit_mat=drug_emb.numpy(),
        train_drug_names=inner_train_drugs,
        train_top500_idx=inner_top500,
    )

    # 5. Prepare inner validation control pools & groups
    val_ctrl_pools: Dict[str, Dict] = {}
    # For unseen inner units, use their controls from inner_val_unseen_ctrl_rows;
    # for seen inner units (held-out pairs / unseen drugs), use their controls from inner_train_ctrl_rows
    all_val_ctrl_rows = np.concatenate([inner_val_unseen_ctrl_rows, inner_train_ctrl_rows])
    for ct in sorted(np.unique(ct_all[all_val_ctrl_rows])):
        pos = all_val_ctrl_rows[ct_all[all_val_ctrl_rows] == ct]
        if len(pos) < 5:
            continue
        Xc = dense_slice(X_csr, pos)
        val_ctrl_pools[ct] = {"X": Xc, "FM": FM_all[pos].copy(), "mean": Xc.mean(axis=0)}

    var_names = adata.var_names
    var_to_idx = {str(v): i for i, v in enumerate(var_names)}
    de_genes = adata.uns[cfg.degs_key]
    df_iv = pd.DataFrame({"comb": comb_all[inner_val_trt_rows], "pos": inner_val_trt_rows})
    raw_val = []
    for comb, sub in df_iv.groupby("comb", observed=True, sort=True):
        if len(sub) <= 5 or "dmso" in str(comb).lower() or "control" in str(comb).lower() or comb not in de_genes:
            continue
        idx_de = np.array(sorted([var_to_idx[g] for g in de_genes[comb] if g in var_to_idx]), dtype=np.int64)
        if len(idx_de) < 2:
            continue
        pos = sub["pos"].to_numpy()
        ct = str(ct_all[pos[0]])
        if ct not in val_ctrl_pools:
            continue
        raw_val.append((str(comb), ct, str(unit_all[pos[0]]), str(drug_all[pos[0]]), float(dose_all[pos[0]]), str(add_all[pos[0]]), idx_de, pos))

    if raw_val:
        iv_pos = np.concatenate([x[7] for x in raw_val])
        iv_codes = np.concatenate([np.full(len(x[7]), gi, dtype=np.int64) for gi, x in enumerate(raw_val)])
        iv_means = fast_sparse_group_means(X_csr, iv_pos, iv_codes, len(raw_val))
    else:
        iv_means = np.zeros((0, adata.n_vars), dtype=np.float32)

    val_groups = []
    for gi, (comb, ct, unit, dr, ds, ak, idx_de, pos) in enumerate(raw_val):
        val_groups.append({
            "comb": comb,
            "cell_type": ct,
            "unit": unit,
            "drug": dr,
            "dose": ds,
            "additive_key": ak,
            "idx_de": idx_de,
            "y_true_mean": iv_means[gi],
            "n_treated": int(len(pos)),
            "is_inner_unseen_ctx": bool(unit in val_units),
            "is_inner_unseen_drug": bool(dr in val_drugs),
        })

    # 6. Extract features + strict components (batched GPU) + exact risk sufficient stats on inner_val
    ctx_feats = {ct: ext.extract_context_features(cp["X"], cp["FM"]) for ct, cp in val_ctrl_pools.items()}
    drug_feat_cache: Dict[Tuple[str, float], Dict[str, float]] = {}

    d_sh_s, _, d_ug, d_og, a_orig_m, a_drug_m = compute_batched_strict_components(
        model, d2i, val_ctrl_pools, val_groups, device, respect_drug_alpha=True
    )

    N_g = len(val_groups)
    G = adata.n_vars
    mu_ctrl = np.zeros((N_g, G), dtype=np.float32)
    mu_true = np.zeros((N_g, G), dtype=np.float32)
    q_exact_add = np.zeros((N_g, G), dtype=np.float32)
    idx_de50 = np.full((N_g, 50), -1, dtype=np.int32)
    for i, g in enumerate(val_groups):
        m0 = val_ctrl_pools[g["cell_type"]]["mean"].astype(np.float32)
        mu_ctrl[i] = m0
        mu_true[i] = g["y_true_mean"].astype(np.float32)
        de = g["idx_de"]
        idx_de50[i, : min(len(de), 50)] = de[: min(len(de), 50)]
        sd = inner_add_mean.get(g["additive_key"], None)
        q_exact_add[i] = np.maximum(m0 + sd, 0.0) if sd is not None else m0

    q_shared_strict = np.maximum(mu_ctrl + d_sh_s, 0.0)
    q_full_ungated = np.maximum(mu_ctrl + d_ug, 0.0)
    q_orig_gated = np.maximum(mu_ctrl + d_og, 0.0)

    meta_cols = [c for c in ("cell_line", "organ", "plate_num") if c in obs.columns]
    ct_meta = obs.drop_duplicates(subset=[cfg.celltype_key]).set_index(cfg.celltype_key)[meta_cols].to_dict("index")

    rows = []
    for i, g in enumerate(val_groups):
        ct = g["cell_type"]
        dr = g["drug"]
        ds = g["dose"]
        m0 = mu_ctrl[i]
        q_sh = q_shared_strict[i]
        q_fu = q_full_ungated[i]

        pfeat_B = ext.extract_prediction_features(q_sh - m0, q_fu - m0, r_hat=q_fu - q_sh)
        pfeat_A = ext.extract_prediction_features(q_exact_add[i] - m0, q_fu - m0, r_hat=q_fu - q_exact_add[i])

        dk = (dr, ds)
        if dk not in drug_feat_cache:
            drug_feat_cache[dk] = ext.extract_drug_features(dr, ds)

        mi = ct_meta.get(ct, {})
        ctx_tag = "unseen_ct" if g["is_inner_unseen_ctx"] else "seen_ct"
        dr_tag = "unseen_drug" if g["is_inner_unseen_drug"] else "seen_drug"
        row = {
            "inner_fold": int(fold_idx),
            "comb": g["comb"],
            "cell_type": ct,
            "cell_line": str(mi.get("cell_line", ct)),
            "organ": str(mi.get("organ", g["unit"])),
            "plate_num": int(mi["plate_num"]) if "plate_num" in mi and pd.notna(mi["plate_num"]) else -1,
            "is_unseen_organ": bool(g["is_inner_unseen_ctx"]),
            "is_inner_unseen_ctx": bool(g["is_inner_unseen_ctx"]),
            "is_inner_unseen_drug": bool(g["is_inner_unseen_drug"]),
            "inner_regime": f"{ctx_tag}_{dr_tag}",
            "drug": dr,
            "dose": ds,
            "drug_dose": f"{dr}__{ds:g}",
            "n_treated": g["n_treated"],
            "alpha_orig_model": float(a_orig_m[i]),
            "alpha_drug_model": float(a_drug_m[i]),
        }
        row.update(ctx_feats[ct])
        row.update(drug_feat_cache[dk])
        row.update(pfeat_B)
        for pk, pv in pfeat_A.items():
            row[f"refA_{pk}"] = pv
        rows.append(row)

    df_fold = pd.DataFrame(rows)
    # Attach exact risk sufficient stats for Ref A (Exact-Add) and Ref B (Strict Shared)
    extra_cols = {}
    for tag, q_ref in (("refA", q_exact_add), ("refB", q_shared_strict)):
        r_t_all = mu_true - q_ref
        r_h_all = q_full_ungated - q_ref
        g_all = compute_group_geometry(r_h_all, r_t_all)
        g_500 = compute_group_geometry(r_h_all[:, inner_top500], r_t_all[:, inner_top500])
        g_de = {k: np.zeros(N_g, dtype=np.bool_ if g_all[k].dtype == np.bool_ else np.float64) for k in g_all}
        for i in range(N_g):
            de = idx_de50[i]
            de = de[de >= 0]
            gi = compute_group_geometry(r_h_all[i, de], r_t_all[i, de])
            for k in g_all:
                g_de[k][i] = gi[k][0]
        for pan, gd in (("de50", g_de), ("top500", g_500), ("all", g_all)):
            for k in ("e_rr", "e_hh", "e_hr", "mse_ref", "mse_full", "mse_oracle", "excess_mse", "alignment", "rel_mag", "alpha_oracle", "shrink_gain", "neg_transfer"):
                extra_cols[f"{tag}_{pan}_{k}"] = gd[k]
    df_fold = pd.concat([df_fold, pd.DataFrame(extra_cols)], axis=1)

    df_fold.to_parquet(parquet_p, index=False)

    grid_a = np.linspace(0.0, 1.0, 21, dtype=np.float32)
    film_g = _compute_inner_film_grid(model, d2i, val_ctrl_pools, val_groups, inner_top500, device, grid_a)
    np.savez_compressed(grid_p, **film_g)

    print(
        f"  [done inner fold {fold_idx}] {N_g} cal groups "
        f"(unseen_ctx={int(df_fold['is_inner_unseen_ctx'].sum())}, seen_held={int((~df_fold['is_inner_unseen_ctx']).sum())}) "
        f"in {time.monotonic()-t0:.1f}s (train={train_sec:.1f}s)",
        flush=True,
    )
    return fold_dir


def merge_inner_folds(out_root: Path, plan: Dict, outer_split_info: Dict, dataset: str, outer_split: str, seed: int) -> Path:
    dfs = []
    grids_de, grids_500, grids_all = [], [], []
    grid_alphas = None
    for k in range(plan["n_folds"]):
        fd = out_root / f"fold_{k}"
        dfs.append(pd.read_parquet(fd / "cal_fold.parquet"))
        gz = np.load(fd / "internal_film_grid.npz")
        grid_alphas = gz["grid_alphas"]
        grids_de.append(gz["mse_de"])
        grids_500.append(gz["mse_top500"])
        grids_all.append(gz["mse_all"])

    df_all = pd.concat(dfs, ignore_index=True)
    # Final non-leakage check: zero outer held_out cell types in merged calibration set!
    leaked = set(df_all["cell_type"].astype(str).unique()) & set(outer_split_info["held_out"])
    assert not leaked, f"LEAKAGE DETECTED in merged calibration data: {leaked}"

    df_all.to_parquet(out_root / "calibration_data.parquet", index=False)
    np.savez_compressed(
        out_root / "internal_film_grid.npz",
        grid_alphas=grid_alphas,
        mse_de=np.concatenate(grids_de, axis=0),
        mse_top500=np.concatenate(grids_500, axis=0),
        mse_all=np.concatenate(grids_all, axis=0),
    )
    meta = {
        "dataset": dataset,
        "outer_split": outer_split,
        "seed": int(seed),
        "outer_split_info": outer_split_info,
        "inner_plan": plan,
        "n_cal_groups": int(len(df_all)),
        "regime_counts": df_all["inner_regime"].value_counts().to_dict(),
        "zero_outer_leakage_verified": True,
    }
    with open(out_root / "cal_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[merged OOC calibration] {out_root} | n={len(df_all)} | regimes={meta['regime_counts']}", flush=True)
    return out_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_PRESETS.keys()))
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--n-folds", type=int, default=4)
    ap.add_argument("--inner-folds", nargs="*", type=int, default=None, help="Run specific fold indices (for multi-GPU parallelism).")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--seen-holdout-frac", type=float, default=0.15)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = DATASET_PRESETS[args.dataset]
    h5_p, emb_p = resolve_data_paths(args.dataset)
    adata, d2i, drug_emb = load_dataset_and_drugs(
        h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    outer_train_rows, outer_split_info = contract(adata, cfg, args.dataset, args.split, args.seed)
    plan = make_inner_fold_plan(adata, cfg, outer_train_rows, args.dataset, args.split, args.n_folds, args.seed)
    out_root = OOC_OUT_ROOT / f"{args.dataset}_{args.split}_s{args.seed}"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        merge_inner_folds(out_root, plan, outer_split_info, args.dataset, args.split, args.seed)
        return

    drug_fp = build_drug_fingerprints(adata, d2i, cfg, radius=2, n_bits=1024, include_fcfp=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_folds = args.inner_folds if args.inner_folds is not None else list(range(plan["n_folds"]))
    for k in run_folds:
        if k < plan["n_folds"]:
            run_inner_fold(
                adata, cfg, d2i, drug_emb, drug_fp, outer_train_rows, outer_split_info,
                plan, k, args.dataset, args.split, args.seed, device, out_root,
                seen_holdout_frac=args.seen_holdout_frac, overwrite=args.overwrite,
            )

    # Auto-merge if all K folds are now complete (check both parquet and film grid to avoid multi-GPU race)
    if all(
        (out_root / f"fold_{k}" / "cal_fold.parquet").exists()
        and (out_root / f"fold_{k}" / "internal_film_grid.npz").exists()
        for k in range(plan["n_folds"])
    ):
        merge_inner_folds(out_root, plan, outer_split_info, args.dataset, args.split, args.seed)


if __name__ == "__main__":
    main()
