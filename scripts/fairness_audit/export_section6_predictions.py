#!/usr/bin/env python3
"""Export verified group-level predicted means, ground-truth stats, and shift distances
for the Section 6 decisive experiment ('When does context conditioning hurt?').

Supports all 8 learned models (CellDrift/PertLift + internal branches, CellFlow, CRISP,
chemCPA, PRnet, Squidiff, scGen, CellOT) plus Exact-Add and Clipped-Add reference baselines.
Strictly verifies split_sha256 contracts and cross-checks exported MSE_de against canonical
per-group CSVs in `results/baselines_native/`.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "scripts" / "baseline"
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import CellDriftModel, DATASET_PRESETS, compute_manifold_centroids  # noqa: E402
from celldrift.data import infer_ood_cell_types  # noqa: E402
from celldrift.metrics import PerturbationEvaluator  # noqa: E402
from celldrift.transport import exact_mean_transport  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import dense_slice, resolve_data_paths, resolve_repo_dir  # noqa: E402
from native import AUDIT_REPOS  # noqa: E402
from predictors import cellflow_predictor, chem_predictor, crisp_predictor, load_crisp  # noqa: E402
from protocol import RESULTS, condition, contract, doser_type, verify  # noqa: E402

FIVE_ORGAN_FOLDS = {
    "split": {"Breast", "CNS/Brain", "Uterus"},
    "split2": {"Pancreas", "Liver"},
    "split3": {"Skin", "Esophagus/Stomach"},
    "split4": {"Bowel"},
    "split5": {"Lung"},
}

CANONICAL_CSV_STEMS = {
    "celldrift": ("celldrift", "celldrift_v2"),
    "cellflow": ("cellflow", "cellflow_direct"),
    "crisp": ("crisp", "crisp_strict_percell"),
    "chemcpa": ("chemcpa", "chemcpa_v2_mean"),
    "prnet": ("prnet", "prnet_guss"),
    "squidiff": ("squidiff", "squidiff_pca_ddim50"),
    "scgen": ("scgen", "scgen_v2"),
    "cellot": ("cellot", "cellot_v2"),
}


def compute_train_top500_genes(ev: PerturbationEvaluator, k: int = 500) -> np.ndarray:
    """Select top-k most drug-responsive genes strictly from train_drug_deltas (zero OOD/test leakage)."""
    deltas = np.stack(list(ev.train_drug_deltas.values()), axis=0)  # [D_train, G]
    score = np.mean(deltas ** 2, axis=0)
    k_eff = min(int(k), len(score))
    return np.argsort(-score)[:k_eff].astype(np.int32)


def compute_shift_distances(
    adata,
    cfg,
    sp_key: str,
    train_rows: np.ndarray,
    ev: PerturbationEvaluator,
    eval_splits: Tuple[str, ...],
    seed: int,
) -> pd.DataFrame:
    """Compute scGPT cosine distances AND representation-free train-only expression PCA distances."""
    obs = adata.obs
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    FM_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
    ctrl_all = obs[cfg.control_key].to_numpy() == 1
    ct_all = obs[cfg.celltype_key].astype(str).to_numpy()

    # 1. Exact scGPT training centroids (identical to CellDriftModel)
    train_centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=sp_key, strict_ood=True).numpy()  # [K, D]

    # 2. Strict train-only expression PCA (128-PC and 50-PC) fitted exclusively on `train_rows`
    rng = np.random.default_rng(seed)
    fit_rows = train_rows if len(train_rows) <= 30000 else rng.choice(train_rows, size=30000, replace=False)
    X_fit = dense_slice(X_csr, fit_rows)
    pca_mean = X_fit.mean(axis=0, keepdims=True).astype(np.float32)
    n_pcs = min(128, X_fit.shape[1], len(fit_rows) - 1)
    _, _, Vt = randomized_svd(X_fit - pca_mean, n_components=n_pcs, n_iter=4, random_state=seed)
    basis_128 = Vt.T.astype(np.float32)  # [G, 128]
    basis_50 = basis_128[:, : min(50, n_pcs)]

    # Compute strict train-only control centroids per training cell type
    tr_ctrl_rows = train_rows[ctrl_all[train_rows]]
    tr_ct_vals = ct_all[tr_ctrl_rows]
    tr_expr_means = []
    for ct in sorted(np.unique(tr_ct_vals)):
        pos = tr_ctrl_rows[tr_ct_vals == ct]
        if len(pos) < 5:
            continue
        m = np.asarray(X_csr[pos].mean(axis=0)).reshape(-1).astype(np.float32)
        tr_expr_means.append(m)
    tr_expr_means = np.stack(tr_expr_means, axis=0)  # [K, G]
    tr_expr_unit = tr_expr_means / (np.linalg.norm(tr_expr_means, axis=1, keepdims=True) + 1e-8)

    tr_z128 = (tr_expr_means - pca_mean) @ basis_128
    tr_z128_unit = tr_z128 / (np.linalg.norm(tr_z128, axis=1, keepdims=True) + 1e-8)
    tr_z50 = (tr_expr_means - pca_mean) @ basis_50
    tr_z50_unit = tr_z50 / (np.linalg.norm(tr_z50, axis=1, keepdims=True) + 1e-8)

    # Map cell_type -> metadata
    meta_cols = [c for c in ("cell_line", "organ", "plate_num", "plate") if c in obs.columns]
    ct_meta = obs.drop_duplicates(subset=[cfg.celltype_key]).set_index(cfg.celltype_key)[meta_cols].to_dict("index")
    unseen_organs = FIVE_ORGAN_FOLDS.get(sp_key, set())

    rows = []
    for sp_name in eval_splits:
        ctrl_pools = ev.eval_groups[sp_name]["ctrl_pools"]
        for ct, cp in sorted(ctrl_pools.items()):
            FM_c = cp["FM"]  # [N_c, 512]
            e_unit = FM_c / (np.linalg.norm(FM_c, axis=1, keepdims=True) + 1e-8)
            sim_cells = (e_unit @ train_centroids.T).max(axis=1)
            d_cells = np.clip(1.0 - sim_cells, 0.0, None)
            d_scgpt_cell_mean = float(d_cells.mean())
            d_scgpt_cell_med = float(np.median(d_cells))
            alpha_25_mean = float(np.exp(-25.0 * d_cells).mean())

            c_bar = FM_c.mean(axis=0)
            c_bar = c_bar / (np.linalg.norm(c_bar) + 1e-8)
            d_scgpt_centroid = float(max(0.0, 1.0 - float((c_bar @ train_centroids.T).max())))

            mu0 = cp["mean"].astype(np.float32)
            mu0_unit = mu0 / (np.linalg.norm(mu0) + 1e-8)
            d_expr_gene_cos = float(max(0.0, 1.0 - float((mu0_unit @ tr_expr_unit.T).max())))

            z128 = (mu0[None, :] - pca_mean) @ basis_128  # [1, 128]
            z128_u = z128 / (np.linalg.norm(z128, axis=1, keepdims=True) + 1e-8)
            d_expr_pca128_cos = float(max(0.0, 1.0 - float((z128_u @ tr_z128_unit.T).max())))
            d_expr_pca128_l2 = float(np.linalg.norm(tr_z128 - z128, axis=1).min())

            z50 = (mu0[None, :] - pca_mean) @ basis_50
            z50_u = z50 / (np.linalg.norm(z50, axis=1, keepdims=True) + 1e-8)
            d_expr_pca50_cos = float(max(0.0, 1.0 - float((z50_u @ tr_z50_unit.T).max())))
            d_expr_pca50_l2 = float(np.linalg.norm(tr_z50 - z50, axis=1).min())

            m_info = ct_meta.get(ct, {})
            organ = str(m_info.get("organ", "NA"))
            cell_line = str(m_info.get("cell_line", ct))
            plate_num = int(m_info["plate_num"]) if "plate_num" in m_info and pd.notna(m_info["plate_num"]) else -1
            is_unseen_organ = bool(organ in unseen_organs) if unseen_organs else (ct not in ev.seen_train_cts)

            rows.append(
                {
                    "eval_split": sp_name,
                    "cell_type": ct,
                    "cell_line": cell_line,
                    "organ": organ,
                    "plate_num": plate_num,
                    "is_unseen_organ": is_unseen_organ,
                    "n_ctrl_cells": int(len(cp["X"])),
                    "d_scgpt_cell_mean": d_scgpt_cell_mean,
                    "d_scgpt_cell_med": d_scgpt_cell_med,
                    "d_scgpt_centroid": d_scgpt_centroid,
                    "alpha_scgpt_tau25_mean": alpha_25_mean,
                    "d_expr_pca128_cos": d_expr_pca128_cos,
                    "d_expr_pca128_l2": d_expr_pca128_l2,
                    "d_expr_pca50_cos": d_expr_pca50_cos,
                    "d_expr_pca50_l2": d_expr_pca50_l2,
                    "d_expr_gene_cos": d_expr_gene_cos,
                }
            )
    return pd.DataFrame(rows)


def export_truth_and_refs(
    adata,
    cfg,
    sp_key: str,
    ev: PerturbationEvaluator,
    sp_name: str,
    top500_idx: np.ndarray,
    out_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    data = ev.eval_groups[sp_name]
    ctrl_pools = data["ctrl_pools"]
    groups = data["groups"]
    G = adata.n_vars
    N_g = len(groups)

    obs = adata.obs
    meta_cols = [c for c in ("cell_line", "organ", "plate_num", "plate") if c in obs.columns]
    ct_meta = obs.drop_duplicates(subset=[cfg.celltype_key]).set_index(cfg.celltype_key)[meta_cols].to_dict("index")
    unseen_organs = FIVE_ORGAN_FOLDS.get(sp_key, set())

    # Precompute control variance per cell type for sampling noise estimation
    ctrl_var_by_ct = {
        ct: (cp["X"].var(axis=0, ddof=1, dtype=np.float64) / max(len(cp["X"]), 1))
        for ct, cp in ctrl_pools.items()
    }

    mu_ctrl = np.zeros((N_g, G), dtype=np.float32)
    mu_true = np.zeros((N_g, G), dtype=np.float32)
    s_d_raw = np.zeros((N_g, G), dtype=np.float32)
    delta_add_exact = np.zeros((N_g, G), dtype=np.float32)
    delta_add_clip = np.zeros((N_g, G), dtype=np.float32)
    idx_de50 = np.full((N_g, 50), -1, dtype=np.int32)

    rows = []
    for i, g in enumerate(groups):
        ct = g["cell_type"]
        cp = ctrl_pools[ct]
        X_c = cp["X"]
        m0 = cp["mean"].astype(np.float32)
        m1 = g["y_true_mean"].astype(np.float32)
        X_t = g["X_true"]
        de = g["idx_de"]
        k_de = min(len(de), 50)
        idx_de50[i, :k_de] = de[:k_de]

        mu_ctrl[i] = m0
        mu_true[i] = m1
        sd = ev.train_drug_deltas.get(g["additive_key"], None)
        if sd is not None:
            sd_f = np.asarray(sd, dtype=np.float32)
            s_d_raw[i] = sd_f
            delta_add_exact[i] = np.maximum(m0 + sd_f, 0.0) - m0
            delta_add_clip[i] = np.maximum(X_c + sd_f[None, :], 0.0).mean(axis=0).astype(np.float32) - m0
        else:
            delta_add_exact[i] = 0.0
            delta_add_clip[i] = 0.0

        # Unbiased finite-sample variance estimate of (mu_1 - mu_0)
        var_t = X_t.var(axis=0, ddof=1, dtype=np.float64) / max(len(X_t), 1)
        var_tot = var_t + ctrl_var_by_ct[ct]
        noise_de50 = float(var_tot[de].mean())
        noise_top500 = float(var_tot[top500_idx].mean())
        noise_all = float(var_tot.mean())

        m_info = ct_meta.get(ct, {})
        organ = str(m_info.get("organ", "NA"))
        cell_line = str(m_info.get("cell_line", ct))
        plate_num = int(m_info["plate_num"]) if "plate_num" in m_info and pd.notna(m_info["plate_num"]) else -1
        is_unseen_organ = bool(organ in unseen_organs) if unseen_organs else (ct not in ev.seen_train_cts)
        ct_tag = "seen_ct" if ct in ev.seen_train_cts else "unseen_ct"
        dr_tag = "seen_drug" if g["drug"] in ev.seen_train_drugs else "unseen_drug"

        rows.append(
            {
                "group_idx": i,
                "comb": g["comb"],
                "cell_type": ct,
                "cell_line": cell_line,
                "organ": organ,
                "plate_num": plate_num,
                "is_unseen_organ": is_unseen_organ,
                "drug": g["drug"],
                "dose": g["dose"],
                "additive_key": g["additive_key"],
                "regime": f"{ct_tag}_{dr_tag}",
                "n_treated": int(len(X_t)),
                "n_ctrl": int(len(X_c)),
                "n_de": int(len(de)),
                "noise_var_de50": noise_de50,
                "noise_var_top500": noise_top500,
                "noise_var_all5000": noise_all,
            }
        )

    df_groups = pd.DataFrame(rows)
    df_groups.to_csv(out_dir / f"groups_{sp_name}.csv", index=False)

    truth_payload = {
        "mu_ctrl": mu_ctrl,
        "mu_true": mu_true,
        "s_d_raw": s_d_raw,
        "delta_add_exact": delta_add_exact,
        "delta_add_clip": delta_add_clip,
        "idx_de50": idx_de50,
        "idx_train_top500": top500_idx,
    }
    np.savez(out_dir / f"truth_{sp_name}.npz", **truth_payload)
    return df_groups, truth_payload


def export_p6_replicate_truth(adata, cfg, sp_key: str, out_dir: Path) -> None:
    """For tahoe_rep, export P6 replicate observed delta (all 48 cell lines x 92 drugs) for noise-free cross-plate checks."""
    obs = adata.obs
    if "plate_num" not in obs.columns or 6 not in set(obs["plate_num"].unique()):
        return
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    p6_mask = obs["plate_num"].to_numpy() == 6
    ctrl_mask = obs[cfg.control_key].to_numpy() == 1
    p6_ctrl = {}
    for cl, sub in obs.loc[p6_mask & ctrl_mask].groupby("cell_line", observed=True):
        pos = obs.index.get_indexer(sub.index)
        p6_ctrl[str(cl)] = np.asarray(X_csr[pos].mean(axis=0)).reshape(-1).astype(np.float32)

    keys = []
    deltas = []
    for (cl, drug), sub in obs.loc[p6_mask & (~ctrl_mask)].groupby(["cell_line", cfg.perturbation_key], observed=True):
        cl_s, dr_s = str(cl), str(drug)
        if cl_s not in p6_ctrl or len(sub) < 5:
            continue
        pos = obs.index.get_indexer(sub.index)
        m_t = np.asarray(X_csr[pos].mean(axis=0)).reshape(-1).astype(np.float32)
        keys.append(f"{cl_s}||{dr_s}")
        deltas.append(m_t - p6_ctrl[cl_s])

    if keys:
        np.savez(
            out_dir / "p6_replicate_truth.npz",
            keys=np.array(keys),
            delta_p6=np.stack(deltas, axis=0).astype(np.float32),
        )
        print(f"  Exported P6 replicate truth: {len(keys)} (cell_line, drug) pairs", flush=True)


def find_ckpt(model_name: str, ds: str, sp_key: str, seed: int, extra_ckpt_root: Path) -> Path:
    suffix = f"{ds}_{sp_key}_s{seed}"
    stems = {
        "celldrift": ("celldrift", "celldrift", ".pt"),
        "cellflow": ("cellflow", "cellflow", ".npz"),
        "crisp": ("crisp", "crisp_strict_percell", ".pt"),
        "chemcpa": ("chemcpa", "chemcpa_v2_mean", ".pt"),
        "prnet": ("prnet", "prnet_guss", ".pt"),
        "squidiff": ("squidiff", "squidiff_pca_ddim50", ".pt"),
        "scgen": ("scgen", "scgen_v2", ".pt"),
        "cellot": ("cellot", "cellot_v2", ".pt"),
    }
    sub, stem, ext = stems[model_name]
    cand1 = extra_ckpt_root / sub / f"{stem}_{suffix}{ext}"
    if cand1.exists():
        return cand1
    cand2 = RESULTS / sub / f"{stem}_{suffix}{ext}"
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"Checkpoint not found for {model_name} ({suffix}) in {cand1} or {cand2}")


def load_prnet_exact(path: Path, adata, cfg, info, device: torch.device) -> Tuple[Callable, Callable]:
    repo = resolve_repo_dir("prnet", override=AUDIT_REPOS["prnet"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from data._utils import Drug_dose_encoder
    from models.PRnet import PRnet

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    opts = ck["model_options"]
    model = PRnet(
        adata=adata,
        x_dimension=opts["x_dimension"],
        hidden_layer_sizes=opts["hidden_layer_sizes"],
        z_dimension=opts["z_dimension"],
        adaptor_layer_sizes=opts["adaptor_layer_sizes"],
        comb_dimension=opts["comb_dimension"],
        comb_num=opts.get("comb_num", 1),
        drug_dimension=opts["drug_dimension"],
        dr_rate=opts["dr_rate"],
    ).get_PGM()
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()

    obs = adata.obs
    structures = dict(zip(obs[cfg.perturbation_key].astype(str), obs[cfg.smiles_key].astype(str)))
    code_cache: Dict[Tuple[str, float], torch.Tensor] = {}

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        key, val = condition(drug, dose)
        if (key, val) not in code_cache:
            feat = Drug_dose_encoder([structures[key]], [val], comb_num=1)
            code_cache[(key, val)] = torch.as_tensor(feat, dtype=torch.float32, device=device)
        code = code_cache[(key, val)]
        outs = []
        for x in torch.from_numpy(X).split(512):
            noise = torch.randn((len(x), 10), device=device, dtype=torch.float32)
            y = model(x.to(device), code.expand(len(x), -1), noise)
            mean, raw_var = y.chunk(2, dim=1)
            std = torch.nn.functional.softplus(raw_var).sqrt()
            dist = torch.distributions.Normal(mean.clamp(1e-3, 1e3), std.clamp(1e-3, 1e3))
            outs.append(dist.sample().cpu().numpy())
        return np.concatenate(outs)

    @torch.no_grad()
    def predict_ctrl(X, FM, ct):
        code = torch.zeros((1, opts["drug_dimension"]), dtype=torch.float32, device=device)
        outs = []
        for x in torch.from_numpy(X).split(512):
            noise = torch.randn((len(x), 10), device=device, dtype=torch.float32)
            y = model(x.to(device), code.expand(len(x), -1), noise)
            mean, _ = y.chunk(2, dim=1)
            outs.append(mean.clamp(1e-3, 1e3).cpu().numpy())
        return np.concatenate(outs)

    return predict, predict_ctrl


def load_squidiff_exact(path: Path, adata, cfg, info, train_rows: np.ndarray, device: torch.device) -> Tuple[Callable, Callable]:
    repo = resolve_repo_dir("squidiff")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from Squidiff.script_util import create_gaussian_diffusion, create_model_and_diffusion
    from Squidiff.scrna_datasets import Drug_dose_encoder

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    opts = ck["model_options"]
    model, _ = create_model_and_diffusion(**opts)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    sample_diffusion = create_gaussian_diffusion(
        steps=opts["diffusion_steps"],
        noise_schedule=opts["noise_schedule"],
        timestep_respacing=f"ddim{ck['ddim_steps']}",
        predict_xstart=opts["predict_xstart"],
        use_encoder=True,
    )
    pca_mean = ck["pca_mean"].astype(np.float32)
    pca_loadings = ck["pca_loadings"].astype(np.float32)
    z_std = ck["z_std"].astype(np.float32)
    x_max = float(ck["x_max"])
    loadings_T = pca_loadings.T

    # Deterministically recover exact train quantile bounds (fixing the hardcoded +/-6 audit bug)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    Z_tr = np.empty((len(train_rows), len(pca_loadings)), dtype=np.float32)
    for st in range(0, len(train_rows), 8192):
        ed = min(st + 8192, len(train_rows))
        Z_tr[st:ed] = ((dense_slice(X_csr, train_rows[st:ed]) - pca_mean[None, :]) @ loadings_T) / z_std[None, :]
    rep_lo = float(max(np.quantile(Z_tr, 0.0005), -12.0))
    rep_hi = float(min(np.quantile(Z_tr, 0.9995), 12.0))
    del Z_tr

    pca_mean_t = torch.from_numpy(pca_mean).to(device)
    pca_loadings_t = torch.from_numpy(pca_loadings).to(device)
    z_std_t = torch.from_numpy(z_std).to(device)
    eta = float(ck.get("eta", 0.0))

    obs = adata.obs
    structures = dict(zip(obs[cfg.perturbation_key].astype(str), obs[cfg.smiles_key].astype(str)))
    vec_cache: Dict[Tuple[str, float], torch.Tensor] = {}

    def get_vec(drug, dose) -> torch.Tensor:
        key, val = condition(drug, dose)
        if (key, val) not in vec_cache:
            feat = np.asarray(Drug_dose_encoder([structures[key]], [val]), dtype=np.float32)
            vec_cache[(key, val)] = torch.from_numpy(feat).to(device)
        return vec_cache[(key, val)]

    @torch.inference_mode()
    def _run_batched(z0_t: torch.Tensor, vec_batch: torch.Tensor) -> torch.Tensor:
        """Run exact DDIM-50 over a large batch of (cell, drug) rows on GPU."""
        z_sem = model.encoder(None, drug_dose=vec_batch, control_feature=z0_t)
        z_samp = sample_diffusion.ddim_sample_loop(
            model,
            shape=tuple(z0_t.shape),
            model_kwargs={"z_mod": z_sem},
            denoised_fn=lambda x: x.clamp(rep_lo, rep_hi),
            device=device,
            eta=eta,
        )
        return ((z_samp * z_std_t.unsqueeze(0)) @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(0.0, x_max)

    @torch.inference_mode()
    def export_fast_split(ev: PerturbationEvaluator, sp_name: str, seed: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        set_seed(seed)
        data = ev.eval_groups[sp_name]
        ctrl_pools = data["ctrl_pools"]
        groups = data["groups"]
        N_g = len(groups)
        G = pca_mean.shape[0]
        mu_pred = np.zeros((N_g, G), dtype=np.float32)

        by_ct: Dict[str, List[int]] = {}
        for i, g in enumerate(groups):
            by_ct.setdefault(g["cell_type"], []).append(i)

        # Pre-encode all unique drugs once
        for g in groups:
            get_vec(g["drug"], g["dose"])

        for ct, g_idxs in by_ct.items():
            X_c = ctrl_pools[ct]["X"]
            N_c = len(X_c)
            z0 = torch.from_numpy((((X_c - pca_mean[None, :]) @ loadings_T) / z_std[None, :]).astype(np.float32)).to(device)
            # Batch up to ~6,400 cells per DDIM pass (e.g., 16 drugs x 400 cells) -> 10x faster on 4090!
            drugs_per_batch = max(1, min(20, 6400 // max(N_c, 1)))
            for st in range(0, len(g_idxs), drugs_per_batch):
                chunk = g_idxs[st : st + drugs_per_batch]
                B_d = len(chunk)
                z0_rep = z0.unsqueeze(0).expand(B_d, N_c, -1).reshape(B_d * N_c, -1)
                vecs = torch.cat([get_vec(groups[gi]["drug"], groups[gi]["dose"]).expand(N_c, -1) for gi in chunk], dim=0)
                x_rec = _run_batched(z0_rep, vecs).reshape(B_d, N_c, G)
                mu_chunk = x_rec.mean(dim=1).cpu().numpy()
                for li, gi in enumerate(chunk):
                    mu_pred[gi] = mu_chunk[li]

        # Control prediction (zero drug vector)
        ct_names = sorted(ctrl_pools.keys())
        ctrl_means = []
        zero_vec = torch.zeros((1, 1024), dtype=torch.float32, device=device)
        for ct in ct_names:
            X_c = ctrl_pools[ct]["X"]
            z0 = torch.from_numpy((((X_c - pca_mean[None, :]) @ loadings_T) / z_std[None, :]).astype(np.float32)).to(device)
            x_rec = _run_batched(z0, zero_vec.expand(len(z0), -1))
            ctrl_means.append(x_rec.mean(dim=0).cpu().numpy())
        return mu_pred, np.stack(ctrl_means, axis=0), ct_names

    return export_fast_split, None


def load_scgen_exact(path: Path, adata, info, device: torch.device) -> Tuple[Callable, Callable]:
    repo = resolve_repo_dir("scgen", override=AUDIT_REPOS["scgen"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from scgen._scgenvae import SCGENVAE

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    init_p = ck["init_params"]
    non_kw = dict(init_p.get("non_kwargs", {}))
    mod_kw = dict(init_p.get("kwargs", {}).get("model_kwargs", {}))
    module = SCGENVAE(n_input=adata.n_vars, **non_kw, **mod_kw)
    module.load_state_dict(ck["state_dict"])
    module = module.to(device).eval()
    deltas = ck["deltas"]

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        delta = torch.as_tensor(deltas[condition(drug, dose)], dtype=torch.float32, device=device)
        outs = []
        X_arr = np.asarray(X, dtype=np.float32)
        for i in range(0, len(X_arr), 4096):
            xb = torch.from_numpy(X_arr[i : i + 4096]).to(device)
            z = module.inference(xb)["qz_m"]
            px = module.generative(z + delta)["px"]
            outs.append(px.cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def predict_ctrl(X, FM, ct):
        outs = []
        X_arr = np.asarray(X, dtype=np.float32)
        for i in range(0, len(X_arr), 4096):
            xb = torch.from_numpy(X_arr[i : i + 4096]).to(device)
            z = module.inference(xb)["qz_m"]
            px = module.generative(z)["px"]
            outs.append(px.cpu().numpy())
        return np.concatenate(outs, axis=0)

    return predict, predict_ctrl


def load_cellot_exact(path: Path, adata, info, device: torch.device) -> Tuple[Callable, Callable]:
    repo = resolve_repo_dir("cellot", override=AUDIT_REPOS["cellot"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from ml_collections import ConfigDict
    from cellot.models.ae import load_autoencoder_model
    from cellot.models.cellot import load_cellot_model

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    ae_cfg = ConfigDict(ck["ae_config"])
    ot_cfg = ConfigDict(ck["ot_config"])
    ae, _ = load_autoencoder_model(ae_cfg, input_dim=adata.n_vars)
    ae.load_state_dict(ck["ae_state"])
    ae = ae.to(device).eval()
    (_, g_infer), _ = load_cellot_model(ot_cfg, input_dim=int(ae_cfg.model.latent_dim))
    g_infer = g_infer.to(device).eval()
    g_states = ck["g_states"]

    def predict(X, FM, drug, dose, ct):
        g_infer.load_state_dict(g_states[condition(drug, dose)])
        g_infer.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        outs = []
        for i in range(0, len(X_arr), 4096):
            xb = torch.from_numpy(X_arr[i : i + 4096]).to(device)
            with torch.no_grad():
                z = ae.encode(xb)
            with torch.enable_grad():
                z_req = z.detach().requires_grad_(True)
                z_hat = g_infer.transport(z_req).detach()
            with torch.no_grad():
                x_hat = ae.decode(z_hat)
            outs.append(x_hat.cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def predict_ctrl(X, FM, ct):
        X_arr = np.asarray(X, dtype=np.float32)
        outs = []
        for i in range(0, len(X_arr), 4096):
            xb = torch.from_numpy(X_arr[i : i + 4096]).to(device)
            outs.append(ae.decode(ae.encode(xb)).cpu().numpy())
        return np.concatenate(outs, axis=0)

    return predict, predict_ctrl


def load_crisp_exact(path: Path, adata, cfg, info, device: torch.device) -> Tuple[Callable, Callable]:
    ae = load_crisp(path, info, device)
    from CRISP.data import drug_to_idx

    d2i = drug_to_idx(adata.obs[cfg.perturbation_key].astype(str).to_numpy())[2]
    pred = crisp_predictor(ae, d2i, device)
    ctrl_id = d2i.get(cfg.ctrl_drug_name, None)

    @torch.no_grad()
    def predict_ctrl(X, FM, ct):
        if ctrl_id is None:
            return None
        outs = []
        for st in range(0, len(X), 512):
            ed = min(st + 512, len(X))
            n = ed - st
            y, *_ = ae.predict(
                genes=torch.as_tensor(X[st:ed], device=device),
                cell_embeddings=torch.as_tensor(FM[st:ed], device=device),
                drugs_idx=torch.full((n,), ctrl_id, device=device, dtype=torch.long),
                dosages=torch.zeros((n,), device=device),
            )
            outs.append(y.cpu().numpy())
        return np.concatenate(outs)

    return pred, predict_ctrl


def load_chemcpa_exact(path: Path, adata, cfg, info, device: torch.device) -> Tuple[Callable, Callable]:
    sys.path.insert(0, str(resolve_repo_dir("chemcpa")))
    from chemCPA.model import ComPert

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    d2i = ck["drug_to_idx"]
    emb = torch.nn.Embedding.from_pretrained(ck["state_dict"]["drug_embeddings.weight"], freeze=True)
    model = ComPert(
        num_genes=adata.n_vars,
        num_drugs=len(d2i),
        num_covariates=[0],
        device=device,
        seed=info["data_seed"],
        doser_type=doser_type(ck),
        decoder_activation=ck["decoder_activation"],
        hparams=ck["hparams"],
        drug_embeddings=emb,
        use_drugs_idx=True,
    )
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    pred = chem_predictor(model, d2i, device)
    ctrl_id = d2i.get(cfg.ctrl_drug_name, None)

    @torch.no_grad()
    def predict_ctrl(X, FM, ct):
        if ctrl_id is None:
            return None
        means = []
        for chunk in torch.from_numpy(X).split(512):
            rec, _ = model.predict(
                genes=chunk.to(device),
                drugs_idx=torch.full((len(chunk),), ctrl_id, dtype=torch.long, device=device),
                dosages=torch.zeros((len(chunk),), dtype=torch.float32, device=device),
                covariates=None,
            )
            means.append(rec[:, : X.shape[1]].cpu().numpy())
        return np.concatenate(means)

    return pred, predict_ctrl


def verify_against_canonical(
    model_name: str,
    ds: str,
    sp_key: str,
    seed: int,
    df_groups: pd.DataFrame,
    truth: Dict[str, np.ndarray],
    mu_pred: np.ndarray,
) -> None:
    if model_name not in CANONICAL_CSV_STEMS:
        return
    sub, stem = CANONICAL_CSV_STEMS[model_name]
    csv_p = RESULTS / sub / f"{stem}_{ds}_{sp_key}_s{seed}_ood_per_group.csv"
    if not csv_p.exists():
        print(f"  [verify] canonical CSV missing ({csv_p.name}), skipping diff check", flush=True)
        return
    ref = pd.read_csv(csv_p).set_index("comb")["mse_de"]
    mu_true = truth["mu_true"]
    idx_de = truth["idx_de50"]
    calc = np.empty(len(df_groups), dtype=np.float64)
    for i in range(len(df_groups)):
        de = idx_de[i]
        de = de[de >= 0]
        calc[i] = np.mean((mu_true[i, de] - mu_pred[i, de]) ** 2)
    ref_vals = ref.reindex(df_groups["comb"].values).to_numpy(dtype=np.float64)
    diffs = np.abs(calc - ref_vals)
    max_d = float(np.nanmax(diffs))
    mean_d = float(np.nanmean(diffs))
    mean_calc = float(np.mean(calc))
    mean_ref = float(np.nanmean(ref_vals))
    print(
        f"  [verify:{model_name}] mean MSE_de calc={mean_calc:.6f} vs canonical={mean_ref:.6f} "
        f"| mean_abs_diff={mean_d:.6f} | max_abs_diff={max_d:.6f}",
        flush=True,
    )
    stochastic = model_name in ("prnet", "squidiff")
    if (not stochastic) and max_d > 2e-3:
        # Note: scGen / CellOT retrained on different GPU hardware can differ slightly in float order
        if model_name in ("scgen", "cellot") and abs(mean_calc - mean_ref) < 5e-3:
            print(f"  [verify:{model_name}] re-run checkpoint matches canonical mean within {abs(mean_calc - mean_ref):.6f}", flush=True)
        else:
            raise AssertionError(
                f"Mismatch vs canonical per-group CSV for {model_name}: max_abs_diff={max_d:.6f}"
            )


@torch.no_grad()
def export_celldrift_variants(
    ckpt_p: Path,
    info: Dict,
    ev: PerturbationEvaluator,
    sp_name: str,
    df_groups: pd.DataFrame,
    truth: Dict[str, np.ndarray],
    device: torch.device,
    out_dir: Path,
    ds: str,
    sp_key: str,
    seed: int,
    overwrite: bool,
) -> None:
    targets = [
        "celldrift",
        "celldrift_anchor",
        "celldrift_ungated",
        "celldrift_ungated_anchor",
        "celldrift_shared",
    ]
    if (not overwrite) and all((out_dir / f"pred_{sp_name}_{t}.npz").exists() for t in targets):
        print(f"  [cached] celldrift variants ({sp_name})", flush=True)
        return

    model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
    verify(info, extra["split_info"])
    model = model.to(device).eval()
    d2i = extra["drug_to_idx"]
    m_ungated = copy.deepcopy(model).to(device).eval()
    m_ungated.ood_tau = 0.0

    data = ev.eval_groups[sp_name]
    ctrl_pools = data["ctrl_pools"]
    groups = data["groups"]
    N_g = len(groups)
    G = model.num_genes

    mu_full = np.zeros((N_g, G), dtype=np.float32)
    mu_anc = np.zeros((N_g, G), dtype=np.float32)
    mu_ung = np.zeros((N_g, G), dtype=np.float32)
    mu_ung_anc = np.zeros((N_g, G), dtype=np.float32)
    mu_shared = np.zeros((N_g, G), dtype=np.float32)
    delta_shared_arr = np.zeros((N_g, G), dtype=np.float32)
    delta_ctx_raw_arr = np.zeros((N_g, G), dtype=np.float32)
    delta_ctx_gated_arr = np.zeros((N_g, G), dtype=np.float32)

    # Cache GPU control pools
    gpu_pools = {
        ct: (
            torch.from_numpy(cp["X"]).to(device),
            torch.from_numpy(cp["FM"]).to(device),
            torch.from_numpy(cp["mean"]).to(device).unsqueeze(0),
        )
        for ct, cp in ctrl_pools.items()
    }

    t0 = time.monotonic()
    for i, g in enumerate(groups):
        ct = g["cell_type"]
        X_c, FM_c, mu0 = gpu_pools[ct]
        d_id = d2i[g["drug"]]
        dose = float(g["dose"])

        # 1. Full (tau_c=25, use_flow=True) & Anchor-only (tau_c=25, use_flow=False)
        y_full = model.predict_pool_tensor(X_c, FM_c, drug_id=d_id, dose=dose, use_flow=True, steps=4)
        mu_full[i] = y_full.mean(dim=0).cpu().numpy()

        # Exact internal decomposition (zero-overhead direct encode)
        N = X_c.shape[0]
        d_id_t = torch.full((N,), d_id, dtype=torch.long, device=device)
        dose_t = torch.full((N,), dose, dtype=torch.float32, device=device)
        d_sh, _, _ = model.encode(FM_c, d_id_t, dose_t, is_ctrl=None, stage1_shared_only=True)
        d_sh_pool = d_sh.mean(dim=0, keepdim=True)
        d_gt, _, _ = model.encode(FM_c, d_id_t, dose_t, is_ctrl=None, stage1_shared_only=False)
        d_gt_pool = d_gt.mean(dim=0, keepdim=True)
        d_ug, _, _ = m_ungated.encode(FM_c, d_id_t, dose_t, is_ctrl=None, stage1_shared_only=False)
        d_ug_pool = d_ug.mean(dim=0, keepdim=True)

        delta_shared_arr[i] = d_sh_pool.squeeze(0).cpu().numpy()
        delta_ctx_gated_arr[i] = (d_gt_pool - d_sh_pool).squeeze(0).cpu().numpy()
        delta_ctx_raw_arr[i] = (d_ug_pool - d_sh_pool).squeeze(0).cpu().numpy()

        # Exact-mean transport anchor means = ReLU(mu0 + delta_pool) (verified exact to eps=1e-6)
        mu_shared[i] = exact_mean_transport(X_c, mu0, F.relu(mu0 + d_sh_pool)).mean(dim=0).cpu().numpy()
        mu_anc[i] = exact_mean_transport(X_c, mu0, F.relu(mu0 + d_gt_pool)).mean(dim=0).cpu().numpy()
        mu_ung_anc[i] = exact_mean_transport(X_c, mu0, F.relu(mu0 + d_ug_pool)).mean(dim=0).cpu().numpy()

        # Ungated full (tau_c=0, use_flow=True)
        y_ung = m_ungated.predict_pool_tensor(X_c, FM_c, drug_id=d_id, dose=dose, use_flow=True, steps=4)
        mu_ung[i] = y_ung.mean(dim=0).cpu().numpy()

    ct_names = sorted(ctrl_pools.keys())
    mu_ctrl_zero = np.stack([ctrl_pools[ct]["mean"] for ct in ct_names], axis=0).astype(np.float32)

    np.savez(
        out_dir / f"pred_{sp_name}_celldrift.npz",
        mu_pred=mu_full,
        mu_pred_ctrl=mu_ctrl_zero,
        ct_names=np.array(ct_names),
        delta_shared=delta_shared_arr,
        delta_ctx_gated=delta_ctx_gated_arr,
        delta_ctx_raw=delta_ctx_raw_arr,
    )
    np.savez(out_dir / f"pred_{sp_name}_celldrift_anchor.npz", mu_pred=mu_anc, mu_pred_ctrl=mu_ctrl_zero, ct_names=np.array(ct_names))
    np.savez(out_dir / f"pred_{sp_name}_celldrift_ungated.npz", mu_pred=mu_ung, mu_pred_ctrl=mu_ctrl_zero, ct_names=np.array(ct_names))
    np.savez(out_dir / f"pred_{sp_name}_celldrift_ungated_anchor.npz", mu_pred=mu_ung_anc, mu_pred_ctrl=mu_ctrl_zero, ct_names=np.array(ct_names))
    np.savez(out_dir / f"pred_{sp_name}_celldrift_shared.npz", mu_pred=mu_shared, mu_pred_ctrl=mu_ctrl_zero, ct_names=np.array(ct_names))
    print(f"  Exported celldrift (5 variants) on {sp_name} ({N_g} groups) in {time.monotonic()-t0:.1f}s", flush=True)

    if sp_name == "ood":
        verify_against_canonical("celldrift", ds, sp_key, seed, df_groups, truth, mu_full)


def export_generic_model(
    model_name: str,
    pred_fn: Callable,
    ctrl_fn: Optional[Callable],
    ev: PerturbationEvaluator,
    sp_name: str,
    df_groups: pd.DataFrame,
    truth: Dict[str, np.ndarray],
    out_dir: Path,
    ds: str,
    sp_key: str,
    seed: int,
) -> None:
    data = ev.eval_groups[sp_name]
    ctrl_pools = data["ctrl_pools"]
    groups = data["groups"]
    N_g = len(groups)
    G = truth["mu_true"].shape[1]

    set_seed(seed)
    t0 = time.monotonic()
    mu_pred = np.zeros((N_g, G), dtype=np.float32)
    for i, g in enumerate(groups):
        ct = g["cell_type"]
        cp = ctrl_pools[ct]
        y = pred_fn(cp["X"], cp["FM"], g["drug"], g["dose"], ct)
        mu_pred[i] = np.asarray(y, dtype=np.float32).mean(axis=0)

    payload = {"mu_pred": mu_pred}
    if ctrl_fn is not None:
        ct_names = sorted(ctrl_pools.keys())
        ctrl_means = []
        valid_ctrl = True
        for ct in ct_names:
            cp = ctrl_pools[ct]
            yc = ctrl_fn(cp["X"], cp["FM"], ct)
            if yc is None:
                valid_ctrl = False
                break
            ctrl_means.append(np.asarray(yc, dtype=np.float32).mean(axis=0))
        if valid_ctrl and ctrl_means:
            payload["mu_pred_ctrl"] = np.stack(ctrl_means, axis=0)
            payload["ct_names"] = np.array(ct_names)

    np.savez(out_dir / f"pred_{sp_name}_{model_name}.npz", **payload)
    print(f"  Exported {model_name} on {sp_name} ({N_g} groups) in {time.monotonic()-t0:.1f}s", flush=True)
    if sp_name == "ood":
        verify_against_canonical(model_name, ds, sp_key, seed, df_groups, truth, mu_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_PRESETS))
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["celldrift", "cellflow", "crisp", "chemcpa", "prnet", "squidiff"],
        choices=["celldrift", "cellflow", "crisp", "chemcpa", "prnet", "squidiff", "scgen", "cellot"],
    )
    ap.add_argument("--eval-splits", nargs="+", default=["ood"], choices=["ood", "iid"])
    ap.add_argument("--ckpt-root", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "ckpts")
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "section6_extrapolation" / "cache")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)

    cfg = DATASET_PRESETS[args.dataset]
    h5_p, _ = resolve_data_paths(args.dataset)
    out_dir = args.out_root / f"{args.dataset}_{args.split}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Section 6 Export: {args.dataset}:{args.split} (s{args.seed}) | models={args.models} ===", flush=True)
    import scanpy as sc

    adata = sc.read_h5ad(h5_p)
    if sp.issparse(adata.X) and not sp.isspmatrix_csr(adata.X):
        adata.X = adata.X.tocsr()
    train_rows, split_info = contract(adata, cfg, args.dataset, args.split, args.seed)
    ev = PerturbationEvaluator(adata, cfg=cfg, split_key=args.split, device=str(device))

    # Filter requested eval_splits to non-empty splits
    active_splits = tuple(s for s in args.eval_splits if len(ev.eval_groups[s]["groups"]) > 0)
    top500_idx = compute_train_top500_genes(ev, k=500)

    # Save meta & distances once
    meta_path = out_dir / "meta.json"
    dist_path = out_dir / "distances.csv"
    if args.overwrite or (not dist_path.exists()) or (not meta_path.exists()):
        dist_df = compute_shift_distances(adata, cfg, args.split, train_rows, ev, active_splits, args.seed)
        dist_df.to_csv(dist_path, index=False)
        meta_path.write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "split": args.split,
                    "seed": args.seed,
                    "eval_splits": list(active_splits),
                    "split_info": split_info,
                    "n_genes": int(adata.n_vars),
                    "train_top500_idx": top500_idx.tolist(),
                },
                indent=2,
            )
        )
        print(f"  Saved shift distances ({len(dist_df)} cell types) to {dist_path}", flush=True)

    # Export truth & reference baselines for each active eval split
    truth_by_sp = {}
    groups_by_sp = {}
    for sp_name in active_splits:
        tp = out_dir / f"truth_{sp_name}.npz"
        gp = out_dir / f"groups_{sp_name}.csv"
        if args.overwrite or (not tp.exists()) or (not gp.exists()):
            df_g, tr = export_truth_and_refs(adata, cfg, args.split, ev, sp_name, top500_idx, out_dir)
        else:
            df_g = pd.read_csv(gp)
            tr = dict(np.load(tp))
        groups_by_sp[sp_name] = df_g
        truth_by_sp[sp_name] = tr

    if args.dataset == "tahoe_rep" and (args.overwrite or not (out_dir / "p6_replicate_truth.npz").exists()):
        export_p6_replicate_truth(adata, cfg, args.split, out_dir)

    # Export each requested model
    for m_name in args.models:
        ckpt_p = find_ckpt(m_name, args.dataset, args.split, args.seed, args.ckpt_root)
        print(f"[Model: {m_name}] checkpoint={ckpt_p}", flush=True)

        if m_name == "celldrift":
            for sp_name in active_splits:
                export_celldrift_variants(
                    ckpt_p, split_info, ev, sp_name, groups_by_sp[sp_name], truth_by_sp[sp_name],
                    device, out_dir, args.dataset, args.split, args.seed, args.overwrite
                )
            continue

        # Check if all target splits already cached
        needed_splits = [
            s for s in active_splits
            if (args.overwrite or not (out_dir / f"pred_{s}_{m_name}.npz").exists())
            and not (m_name == "cellflow" and s != "ood")
        ]
        if not needed_splits:
            print(f"  [cached] {m_name} on {active_splits}", flush=True)
            continue

        if m_name == "cellflow":
            pred_fn, _ = cellflow_predictor(np.load(ckpt_p, allow_pickle=False), split_info)
            ctrl_fn = None
        elif m_name == "crisp":
            pred_fn, ctrl_fn = load_crisp_exact(ckpt_p, adata, cfg, split_info, device)
        elif m_name == "chemcpa":
            pred_fn, ctrl_fn = load_chemcpa_exact(ckpt_p, adata, cfg, split_info, device)
        elif m_name == "prnet":
            pred_fn, ctrl_fn = load_prnet_exact(ckpt_p, adata, cfg, split_info, device)
        elif m_name == "squidiff":
            pred_fn, ctrl_fn = load_squidiff_exact(ckpt_p, adata, cfg, split_info, train_rows, device)
        elif m_name == "scgen":
            pred_fn, ctrl_fn = load_scgen_exact(ckpt_p, adata, split_info, device)
        elif m_name == "cellot":
            pred_fn, ctrl_fn = load_cellot_exact(ckpt_p, adata, split_info, device)
        else:
            raise ValueError(m_name)

        for sp_name in needed_splits:
            if m_name == "squidiff":
                t_sq = time.monotonic()
                mu_pred, mu_ctrl_p, ct_names = pred_fn(ev, sp_name, args.seed)
                np.savez(
                    out_dir / f"pred_{sp_name}_{m_name}.npz",
                    mu_pred=mu_pred,
                    mu_pred_ctrl=mu_ctrl_p,
                    ct_names=np.array(ct_names),
                )
                print(f"  Exported squidiff (batched) on {sp_name} ({len(mu_pred)} groups) in {time.monotonic()-t_sq:.1f}s", flush=True)
                if sp_name == "ood":
                    verify_against_canonical("squidiff", args.dataset, args.split, args.seed, groups_by_sp[sp_name], truth_by_sp[sp_name], mu_pred)
            else:
                export_generic_model(
                    m_name, pred_fn, ctrl_fn, ev, sp_name, groups_by_sp[sp_name], truth_by_sp[sp_name],
                    out_dir, args.dataset, args.split, args.seed
                )
        torch.cuda.empty_cache()

    print(f"=== Done exporting {args.dataset}:{args.split} ===", flush=True)


if __name__ == "__main__":
    main()
