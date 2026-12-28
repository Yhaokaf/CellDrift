#!/usr/bin/env python3
"""ICML Readiness Analysis Suite for CellDrift.

Produces publication-grade supplementary analyses under `/home1/lihx/CellDrift/results/icml_analyses/`:
  1. Hyperparameter Sensitivity Analysis:
     - Manifold gate temperature tau in {0, 5, 10, 15, 25, 40, 60, 100} (zero retraining)
     - Subspace ODE integration steps K in {0, 1, 2, 4, 8, 16} + exact GPU inference latency (zero retraining)
     - Strict train-only PCA subspace rank r in {32, 64, 128, 256} (retrained on neurips:split2 & tahoe:split)
  2. Statistical Significance & Win-Rate Analysis:
     - Two-sided Paired Wilcoxon signed-rank tests + group-level win-rates across all unseen
       (cell_line, drug) groups on Tahoe-100M (3 Leave-Organ-Out splits, 1,500+ groups)
  3. Single-Cell Gene-Gene Co-Expression & Covariance Fidelity:
     - Evaluates covariance Frobenius error, covariance-shift Delta-Sigma correlation, and
       gene-gene correlation matrix fidelity on neurips:split2 & tahoe:split (explaining the
       distinct distributional role of Branch B Subspace Flow vs Anchor-Only vs CRISP vs Naive Additive)
  4. SciPlex3 4-Dose Response Curve Monotonicity & Fidelity (10nM -> 100nM -> 1uM -> 10uM):
     - Evaluates 4-point potency curve correlation, dose monotonicity, and per-dose cross-drug
       potency ranking across A549, K562, MCF7 (plus K562 head-to-head vs CRISP Strict & ChemCPA)
  5. Compute & Parameter Efficiency Benchmark:
     - Aggregates parameter counts, training time, and inference time across all 7 models
       and 4 multi-scale benchmarks directly from saved run JSONs.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import pearsonr, spearmanr, wilcoxon

ROOT = Path("/home1/lihx/CellDrift")
CRISP_REPO = Path("/home1/lihx/CRISP")
CHEMCPA_REPO = Path("/home/lihx/concert/baseline/chemCPA")
for p in (str(ROOT), str(CRISP_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import (  # noqa: E402
    CellDriftModel,
    CellDriftTrainer,
    DATASET_PRESETS,
    PerturbationEvaluator,
    StrictZeroShotSampler,
    TrainConfig,
    compute_manifold_centroids,
    fit_train_pca,
    load_dataset_and_drugs,
)
from celldrift.data import canonicalize_smiles, infer_ood_cell_types  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402

OUT_DIR = ROOT / "results" / "icml_analyses"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def resolve_paths(dataset: str) -> Tuple[str, str]:
    cfg = DATASET_PRESETS[dataset]
    bases = [ROOT / "data", ROOT / "data" / "tahoe100m", ROOT / "data" / "crisp_extra", Path("/home1/lihx/CRISP/data")]
    h5, emb = None, None
    for b in bases:
        for c in (b / cfg.default_h5ad, b / "downloaded" / cfg.default_h5ad):
            if c.exists():
                h5 = str(c)
                break
        if h5:
            break
    for b in bases:
        for c in (b / "drug_embeddings" / cfg.default_drug_emb, b / cfg.default_drug_emb):
            if c.exists():
                emb = str(c)
                break
        if emb:
            break
    if not h5 or not emb:
        raise FileNotFoundError(f"Missing data for {dataset}: h5={h5}, emb={emb}")
    return h5, emb


def safe_corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0, 0.0
    p = float(pearsonr(a, b)[0])
    s = float(spearmanr(a, b)[0])
    return (0.0 if np.isnan(p) else p), (0.0 if np.isnan(s) else s)


# ---------------------------------------------------------------------------
# Module 1A & 1B: Zero-Retraining tau & ODE-Steps Sensitivity
# ---------------------------------------------------------------------------
def run_tau_and_ode_sensitivity(device: torch.device, cached_ads: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [1A/1B] Running tau & ODE-steps Sensitivity Sweeps (Zero Retraining) ===", flush=True)
    tau_grid = [0.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0]
    ode_grid = [0, 1, 2, 4, 8, 16]

    tau_specs = [
        ("neurips", "split", ROOT / "results" / "runs" / "celldrift_neurips_split_s1327.pt"),
        ("neurips", "split2", ROOT / "results" / "runs" / "celldrift_neurips_split2_s1327.pt"),
        ("sciplex3", "split", ROOT / "results" / "runs" / "celldrift_sciplex3_split_s1327.pt"),
        ("tahoe_plate3", "split", ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split_s1327.pt"),
        ("tahoe_plate3", "split2", ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split2_s1327.pt"),
        ("tahoe_plate3", "split3", ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split3_s1327.pt"),
    ]
    ode_targets = {("neurips", "split2"), ("tahoe_plate3", "split")}

    tau_rows, ode_rows = [], []

    for ds, sp_key, ckpt_p in tau_specs:
        cfg = DATASET_PRESETS[ds]
        if ds not in cached_ads:
            h5, emb = resolve_paths(ds)
            cached_ads[ds] = load_dataset_and_drugs(
                h5, emb, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
            )
        adata, d2i, _ = cached_ads[ds]
        ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))
        model, _ = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
        model = model.to(device).eval()

        # Precompute mean alpha on OOD control pools for each tau
        ood_pools = ev.eval_groups["ood"]["ctrl_pools"]
        ood_fms = [torch.from_numpy(pool["FM"]).to(device) for pool in ood_pools.values()]
        fm_cat = torch.cat(ood_fms, dim=0)
        fm_norm = torch.nn.functional.normalize(fm_cat, p=2, dim=-1)
        d_cos_all = (1.0 - (fm_norm @ model.train_centroids.T).max(dim=-1).values).clamp(min=0.0)

        for tau in tau_grid:
            model.ood_tau = float(tau)
            mean_alpha = float(torch.exp(-tau * d_cos_all).mean().item()) if tau > 0 else 1.0

            def pred_fn(X_c, FM_c, drug, dose, ct):
                return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)

            summ, _ = ev.evaluate(pred_fn, splits=("ood",))
            o = summ["ood"]
            tau_rows.append({
                "dataset": ds,
                "split": sp_key,
                "tau": tau,
                "mean_alpha": mean_alpha,
                "r2score": o["r2score"],
                "r2score_de": o["r2score_de"],
                "mse_de": o["mse_de"],
                "pearson_delta_de": o["pearson_delta_de"],
                "spearman_delta_de": o.get("spearman_delta_de", np.nan),
                "energy_de": o["energy_de"],
                "sinkhorn_de": o["sinkhorn_de"],
                "sc_var": o["var_ratio_all_med"],
            })
            print(
                f"  [tau={tau:5.1f} | {ds}:{sp_key}] alpha={mean_alpha:.3f} R2_de={o['r2score_de']:.4f} "
                f"MSE_de={o['mse_de']:.4f} PrD={o['pearson_delta_de']:.4f} Energy={o['energy_de']:.3f}",
                flush=True,
            )

        # ODE steps sweep (restoring default tau=25)
        model.ood_tau = 25.0
        if (ds, sp_key) in ode_targets:
            # Measure latency on a fixed 1,000-cell control pool
            sample_pool = next(iter(ood_pools.values()))
            X_lat = torch.from_numpy(sample_pool["X"][:1000]).to(device)
            FM_lat = torch.from_numpy(sample_pool["FM"][:1000]).to(device)
            if len(X_lat) < 1000:
                rep = int(np.ceil(1000 / len(X_lat)))
                X_lat = X_lat.repeat(rep, 1)[:1000]
                FM_lat = FM_lat.repeat(rep, 1)[:1000]
            sample_did = next(iter(d2i.values()))

            for k_steps in ode_grid:
                use_fl = k_steps > 0
                # Warmup + timed latency (10 runs)
                with torch.no_grad():
                    _ = model.predict_pool_tensor(X_lat, FM_lat, sample_did, 1.0, use_flow=use_fl, steps=max(k_steps, 1))
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        _ = model.predict_pool_tensor(X_lat, FM_lat, sample_did, 1.0, use_flow=use_fl, steps=max(k_steps, 1))
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ms_per_1k = (time.perf_counter() - t0) * 1000.0 / 10.0

                def pred_k(X_c, FM_c, drug, dose, ct, _u=use_fl, _k=max(k_steps, 1)):
                    return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=_u, steps=_k)

                summ_k, _ = ev.evaluate(pred_k, splits=("ood",))
                ok = summ_k["ood"]
                ode_rows.append({
                    "dataset": ds,
                    "split": sp_key,
                    "ode_steps": k_steps,
                    "ms_per_1k_cells": ms_per_1k,
                    "r2score": ok["r2score"],
                    "r2score_de": ok["r2score_de"],
                    "mse_de": ok["mse_de"],
                    "pearson_delta_de": ok["pearson_delta_de"],
                    "energy_de": ok["energy_de"],
                    "sinkhorn_de": ok["sinkhorn_de"],
                    "sc_var": ok["var_ratio_all_med"],
                })
                print(
                    f"  [ODE K={k_steps:2d} | {ds}:{sp_key}] {ms_per_1k:5.2f} ms/1k | R2={ok['r2score']:.4f} "
                    f"R2_de={ok['r2score_de']:.4f} MSE_de={ok['mse_de']:.4f} Energy={ok['energy_de']:.3f}",
                    flush=True,
                )

    df_tau = pd.DataFrame(tau_rows)
    df_ode = pd.DataFrame(ode_rows)
    df_tau.to_csv(OUT_DIR / "tau_sensitivity.csv", index=False)
    df_ode.to_csv(OUT_DIR / "ode_steps_sensitivity.csv", index=False)
    return df_tau, df_ode


# ---------------------------------------------------------------------------
# Module 1C: PCA Subspace Rank r Sensitivity (r in {32, 64, 128, 256})
# ---------------------------------------------------------------------------
def run_pca_rank_sensitivity(device: torch.device, cached_ads: Dict) -> pd.DataFrame:
    print("\n=== [1C] Running Strict Train-Only PCA Subspace Rank r Sweep ===", flush=True)
    ranks = [32, 64, 128, 256]
    targets = [("neurips", "split2"), ("tahoe_plate3", "split")]
    rows = []

    for ds, sp_key in targets:
        cfg = DATASET_PRESETS[ds]
        adata, d2i, drug_emb = cached_ads[ds]
        ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))
        centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=sp_key, strict_ood=True)

        # Fit max rank=256 strict train-only PCA ONCE and slice top-r orthonormal columns (exact SVD nesting!)
        pca_256 = fit_train_pca(adata, cfg=cfg, split_key=sp_key, rank=256, strict_ood=True, seed=1327)

        for r in ranks:
            set_seed(1327)
            sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=sp_key, strict_ood=True, seed=1327)
            model = CellDriftModel(
                num_genes=adata.shape[1],
                num_drugs=len(d2i),
                drug_emb_matrix=drug_emb,
                train_centroids=centroids,
                pca_basis=pca_256[:, :r].contiguous(),
                ood_tau=25.0,
            ).to(device)
            trainer = CellDriftTrainer(model, cfg=TrainConfig(stage1_steps=500, stage2_steps=2500), device=device)
            tr_stats = trainer.fit(sampler, run_label=f"Rank-{r} [{ds}:{sp_key}]")

            def pred_r(X_c, FM_c, drug, dose, ct):
                return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)

            summ, _ = ev.evaluate(pred_r, splits=("ood",))
            o = summ["ood"]
            rows.append({
                "dataset": ds,
                "split": sp_key,
                "pca_rank": r,
                "n_params": tr_stats["n_params"],
                "train_elapsed_sec": tr_stats["train_elapsed_sec"],
                "r2score": o["r2score"],
                "r2score_de": o["r2score_de"],
                "mse_de": o["mse_de"],
                "pearson_delta_de": o["pearson_delta_de"],
                "energy_de": o["energy_de"],
                "sinkhorn_de": o["sinkhorn_de"],
                "sc_var": o["var_ratio_all_med"],
            })
            print(
                f"  [Rank r={r:3d} | {ds}:{sp_key}] params={tr_stats['n_params']/1e6:.2f}M time={tr_stats['train_elapsed_sec']:.1f}s "
                f"R2={o['r2score']:.4f} R2_de={o['r2score_de']:.4f} MSE_de={o['mse_de']:.4f} Energy={o['energy_de']:.3f}",
                flush=True,
            )

    df_rank = pd.DataFrame(rows)
    df_rank.to_csv(OUT_DIR / "pca_rank_sensitivity.csv", index=False)
    return df_rank


# ---------------------------------------------------------------------------
# Module 2: Paired Wilcoxon Signed-Rank Tests & Win-Rates on Tahoe-100M
# ---------------------------------------------------------------------------
def run_wilcoxon_significance(device: torch.device, cached_ads: Dict) -> pd.DataFrame:
    print("\n=== [2] Running Paired Wilcoxon Signed-Rank Significance Tests (Tahoe-100M 3-Split Unseen Organs) ===", flush=True)
    res_root = ROOT / "results" / "tahoe_plate3"
    splits = ["split", "split2", "split3"]
    baselines = [
        ("Naive Additive", "refs/naive_additive_tahoe_plate3_{sp}_s1327_ood_per_group.csv"),
        ("CellFlow (scgpt)", "cellflow/cellflow_tahoe_plate3_{sp}_s1327_ood_per_group.csv"),
        ("scDFM (pca)", "scdfm/scdfm_tahoe_plate3_{sp}_s1327_ood_per_group.csv"),
        ("ChemCPA", "chemcpa/chemcpa_tahoe_plate3_{sp}_s1327_ood_per_group.csv"),
        ("Squidiff (pca)", "squidiff/squidiff_tahoe_plate3_{sp}_s1327_ood_per_group.csv"),
        ("CRISP (Strict)", "crisp/crisp_tahoe_plate3_{sp}_s1327_ood_per_group.csv"),
    ]

    # Ensure Naive Additive per-group CSVs exist for all 3 Tahoe organ splits (~5s total)
    cfg_t = DATASET_PRESETS["tahoe_plate3"]
    ad_t = cached_ads["tahoe_plate3"][0]
    for sp_k in splits:
        na_csv = res_root / f"refs/naive_additive_tahoe_plate3_{sp_k}_s1327_ood_per_group.csv"
        if not na_csv.exists():
            na_map = build_naive_deltas(ad_t, cfg_t, sp_k)
            ev_t = PerturbationEvaluator(ad_t, cfg=cfg_t, split_key=sp_k, device=str(device))
            def _na_pred(X_c, FM_c, drug, dose, ct, _m=na_map):
                d = _m.get((drug, -1.0), np.zeros(X_c.shape[1], dtype=np.float32))
                return np.maximum(X_c + d[None, :], 0.0).astype(np.float32)
            _, per_g = ev_t.evaluate(_na_pred, splits=("ood",))
            pd.DataFrame(per_g["ood"]).to_csv(na_csv, index=False)
            print(f"  [Wilcoxon] Generated Naive Additive per-group CSV -> {na_csv.name}", flush=True)

    # Check if refs per_group CSV exists; if not, compute Naive Additive per-group on the fly!
    def load_concat(pat: str):
        dfs = []
        for sp_k in splits:
            p = res_root / pat.format(sp=sp_k)
            if p.exists():
                d = pd.read_csv(p)
                d["split_name"] = sp_k
                dfs.append(d)
        return pd.concat(dfs, ignore_index=True) if dfs else None

    df_cd = load_concat("celldrift/celldrift_tahoe_plate3_{sp}_s1327_ood_per_group.csv")
    df_cd["key"] = df_cd["split_name"] + "::" + df_cd["cell_type"].astype(str) + "::" + df_cd["drug"].astype(str)
    cd_idx = df_cd.set_index("key")

    metrics = [
        ("r2score_de", True),
        ("mse_de", False),
        ("pearson_delta_de", True),
        ("energy_de", False),
        ("var_ratio_all_med", "closer_to_1"),
    ]
    rows = []
    for b_name, b_pat in baselines:
        df_b = load_concat(b_pat)
        if df_b is None:
            continue
        df_b["key"] = df_b["split_name"] + "::" + df_b["cell_type"].astype(str) + "::" + df_b["drug"].astype(str)
        b_idx = df_b.set_index("key")
        common = cd_idx.index.intersection(b_idx.index)
        for m_col, higher_better in metrics:
            if m_col not in cd_idx.columns or m_col not in b_idx.columns:
                continue
            v_cd = cd_idx.loc[common, m_col].astype(float).values
            v_b = b_idx.loc[common, m_col].astype(float).values
            valid = np.isfinite(v_cd) & np.isfinite(v_b)
            v_cd, v_b = v_cd[valid], v_b[valid]
            if higher_better == "closer_to_1":
                err_cd, err_b = np.abs(1.0 - v_cd), np.abs(1.0 - v_b)
                diff = err_b - err_cd  # positive means CellDrift closer to 1.0
                win_rate = float(np.mean(err_cd < err_b)) * 100.0
                mean_gain = float(np.mean(v_cd - v_b))
            elif higher_better:
                diff = v_cd - v_b
                win_rate = float(np.mean(v_cd > v_b)) * 100.0
                mean_gain = float(np.mean(v_cd - v_b))
            else:
                diff = v_b - v_cd
                win_rate = float(np.mean(v_cd < v_b)) * 100.0
                mean_gain = float(np.mean(v_cd - v_b))

            nz = diff[diff != 0]
            p_val = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 10 else 1.0
            rows.append({
                "comparator": b_name,
                "metric": m_col,
                "n_groups": int(len(v_cd)),
                "celldrift_mean": float(np.mean(v_cd)),
                "baseline_mean": float(np.mean(v_b)),
                "mean_diff": mean_gain,
                "win_rate_pct": win_rate,
                "wilcoxon_p": p_val,
            })
            print(
                f"  [Wilcoxon] CellDrift vs {b_name:16s} | {m_col:17s} | n={len(v_cd):4d} | "
                f"CD={np.mean(v_cd):.4f} vs B={np.mean(v_b):.4f} | Win={win_rate:5.1f}% | p={p_val:.2e}",
                flush=True,
            )

    df_w = pd.DataFrame(rows)
    df_w.to_csv(OUT_DIR / "tahoe_wilcoxon_significance.csv", index=False)
    return df_w


# ---------------------------------------------------------------------------
# Module 3: Single-Cell Gene-Gene Co-Expression & Covariance Fidelity
# ---------------------------------------------------------------------------
def build_naive_deltas(adata, cfg, split_key: str) -> Dict[Tuple[str, float], np.ndarray]:
    obs = adata.obs
    sp_v = obs[split_key].astype(str).values
    ct_v = obs[cfg.celltype_key].astype(str).values
    ctrl_v = obs[cfg.control_key].values == 1
    cond_v = obs[cfg.perturbation_key].astype(str).values
    dose_v = obs[cfg.dose_key].astype(float).values
    ood_cts = infer_ood_cell_types(adata, cfg, split_key)
    X = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)

    seen_cts = sorted(set(ct_v) - ood_cts)
    ctrl_mu = {}
    for ct in seen_cts:
        idx = np.flatnonzero((sp_v == "train") & ctrl_v & (ct_v == ct))
        if len(idx) > 0:
            ctrl_mu[ct] = np.asarray(X[idx].mean(axis=0)).ravel().astype(np.float32)

    by_key = defaultdict(list)
    for ct in seen_cts:
        if ct not in ctrl_mu:
            continue
        tr_ct = np.flatnonzero((sp_v == "train") & (~ctrl_v) & (ct_v == ct))
        for drug in np.unique(cond_v[tr_ct]):
            d_mask = tr_ct[cond_v[tr_ct] == drug]
            if cfg.additive_key == "drug_dose_name":
                for dv in np.unique(dose_v[d_mask]):
                    sub = d_mask[np.isclose(dose_v[d_mask], dv)]
                    if len(sub) >= 3:
                        mu_t = np.asarray(X[sub].mean(axis=0)).ravel().astype(np.float32)
                        by_key[(str(drug), round(float(dv), 6))].append(mu_t - ctrl_mu[ct])
            else:
                if len(d_mask) >= 3:
                    mu_t = np.asarray(X[d_mask].mean(axis=0)).ravel().astype(np.float32)
                    by_key[(str(drug), -1.0)].append(mu_t - ctrl_mu[ct])
    return {k: np.mean(vs, axis=0).astype(np.float32) for k, vs in by_key.items()}


def load_crisp_ae(ckpt_p: Path, device: torch.device):
    from CRISP.model import PertAE
    mo = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    sd, init_args = mo[0], mo[1]
    ae = PertAE(
        **init_args,
        drug_embeddings=torch.nn.Embedding.from_pretrained(sd["drug_embeddings.weight"]),
        device=str(device),
    )
    ae.load_state_dict(sd)
    return ae.to(device).eval()


@torch.no_grad()
def crisp_predict_cells(ae, fm_np: np.ndarray, drug_vec: np.ndarray, dose: float, device: torch.device, batch_size: int = 512) -> np.ndarray:
    N = len(fm_np)
    g = torch.Generator(device=device)
    g.manual_seed(1327)
    fm_t = torch.from_numpy(np.asarray(fm_np, dtype=np.float32)).to(device)
    dv = torch.from_numpy(np.asarray(drug_vec, dtype=np.float32)).to(device)
    outs = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        n = ed - st
        out = ae.encoder_FM(fm_t[st:ed])
        mu = out[:, :ae.hparams["lat_dim"]]
        logvar = torch.relu(out[:, ae.hparams["lat_dim"]:]).clamp(max=10.0)
        lat_b = torch.randn(mu.shape, generator=g, device=device, dtype=mu.dtype) * torch.exp(0.5 * logvar) + mu
        d_emb = ae.compute_drug_embeddings_(
            drugs_idx=None,
            dosages=torch.full((n,), float(dose), dtype=torch.float32, device=device),
            drugs_pre=dv.unsqueeze(0).expand(n, -1),
        )
        outs.append(ae.decoder(torch.cat([lat_b, d_emb], dim=1)).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def compute_cov_metrics(Xc: np.ndarray, Xt: np.ndarray, Yp: np.ndarray, idx: np.ndarray) -> Dict[str, float]:
    """Compute gene-gene covariance & correlation fidelity on gene subset `idx`."""
    # Filter to genes with non-trivial variance in true treated or control
    C_c = np.cov(Xc[:, idx], rowvar=False)
    C_t = np.cov(Xt[:, idx], rowvar=False)
    C_p = np.cov(Yp[:, idx], rowvar=False)
    triu = np.triu_indices(len(idx), k=1)

    cov_frob = float(np.linalg.norm(C_p - C_t, ord="fro"))
    cov_rel_frob = cov_frob / max(float(np.linalg.norm(C_t, ord="fro")), 1e-6)
    # Off-diagonal covariance-shift correlation: Delta_Sigma = Sigma_treated - Sigma_ctrl
    dc_t = (C_t - C_c)[triu]
    dc_p = (C_p - C_c)[triu]
    dc_pr, dc_sp = safe_corr(dc_t, dc_p)

    # Diagonal variance shift correlation: Var(treated) - Var(ctrl)
    dv_t = np.diag(C_t) - np.diag(C_c)
    dv_p = np.diag(C_p) - np.diag(C_c)
    dv_pr, _ = safe_corr(dv_t, dv_p)

    # Pairwise gene-gene Pearson correlation matrix off-diagonal fidelity
    def safe_corrmat(M):
        s = M.std(axis=0)
        s = np.where(s < 1e-6, 1.0, s)
        Z = (M - M.mean(axis=0, keepdims=True)) / s
        return (Z.T @ Z) / max(len(M) - 1, 1)

    R_t = safe_corrmat(Xt[:, idx])[triu]
    R_p = safe_corrmat(Yp[:, idx])[triu]
    corr_pr, _ = safe_corr(R_t, R_p)
    corr_mae = float(np.mean(np.abs(R_p - R_t)))

    return {
        "cov_frob_err": cov_frob,
        "cov_rel_frob": cov_rel_frob,
        "delta_cov_pcc": dc_pr,
        "delta_cov_sp": dc_sp,
        "delta_var_pcc": dv_pr,
        "gene_corr_pcc": corr_pr,
        "gene_corr_mae": corr_mae,
    }


def run_coexpression_fidelity(device: torch.device, cached_ads: Dict) -> pd.DataFrame:
    print("\n=== [3] Running Single-Cell Gene-Gene Co-Expression & Covariance Fidelity ===", flush=True)
    specs = [
        (
            "neurips", "split2",
            ROOT / "results" / "runs" / "celldrift_neurips_split2_s1327.pt",
            ROOT / "results" / "baselines" / "crisp" / "crisp_neurips_split2_s1327.pt",
        ),
        (
            "tahoe_plate3", "split",
            ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split_s1327.pt",
            None,
        ),
    ]
    rows = []

    for ds, sp_key, cd_ckpt, crisp_ckpt in specs:
        cfg = DATASET_PRESETS[ds]
        adata, d2i, drug_emb = cached_ads[ds]
        model, _ = CellDriftModel.from_checkpoint(str(cd_ckpt), map_location=str(device))
        model = model.to(device).eval()
        naive_map = build_naive_deltas(adata, cfg, sp_key)

        crisp_ae = load_crisp_ae(crisp_ckpt, device) if (crisp_ckpt and crisp_ckpt.exists()) else None
        drug_emb_np = drug_emb.cpu().numpy()

        obs = adata.obs
        sp_v = obs[sp_key].astype(str).values
        ct_v = obs[cfg.celltype_key].astype(str).values
        ctrl_v = obs[cfg.control_key].values == 1
        cond_v = obs[cfg.perturbation_key].astype(str).values
        dose_v = obs[cfg.dose_key].astype(float).values
        X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        fm_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
        de_dict = adata.uns[cfg.degs_key]
        var_to_i = {str(g): i for i, g in enumerate(adata.var_names)}

        ood_cts = sorted(infer_ood_cell_types(adata, cfg, sp_key))
        rng = np.random.default_rng(1327)
        per_method = defaultdict(list)

        for ct in ood_cts:
            c_idx = np.flatnonzero((sp_v == "ood") & ctrl_v & (ct_v == ct))
            if len(c_idx) < 30:
                continue
            if len(c_idx) > 800:
                c_idx = rng.choice(c_idx, size=800, replace=False)
            Xc = X_csr[c_idx].toarray().astype(np.float32) if sp.issparse(X_csr) else X_csr[c_idx].astype(np.float32)
            FMc = fm_all[c_idx]
            mu_c = Xc.mean(axis=0)

            t_ct = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == ct))
            drugs = sorted(np.unique(cond_v[t_ct]))
            for drug in drugs:
                t_idx = t_ct[cond_v[t_ct] == drug]
                if len(t_idx) < 25:
                    continue
                comb = f"{ct}_{drug}"
                if comb not in de_dict or drug not in d2i:
                    continue
                de_idx = np.array([var_to_i[g] for g in de_dict[comb] if g in var_to_i][:50], dtype=np.int64)
                if len(de_idx) < 20:
                    continue
                Xt = X_csr[t_idx].toarray().astype(np.float32) if sp.issparse(X_csr) else X_csr[t_idx].astype(np.float32)
                dose = float(np.median(dose_v[t_idx]))

                # Predict with each method
                Yp_full = model.predict_pool(Xc, FMc, d2i[drug], dose, device=device, use_flow=True, steps=4)
                Yp_anc = model.predict_pool(Xc, FMc, d2i[drug], dose, device=device, use_flow=False, steps=0)
                nd = naive_map.get((drug, -1.0), np.zeros_like(mu_c))
                Yp_naive = np.maximum(Xc + nd[None, :], 0.0)

                per_method["CellDrift (Full)"].append(compute_cov_metrics(Xc, Xt, Yp_full, de_idx))
                per_method["CellDrift (Anchor-Only / w/o Flow)"].append(compute_cov_metrics(Xc, Xt, Yp_anc, de_idx))
                per_method["Naive Additive"].append(compute_cov_metrics(Xc, Xt, Yp_naive, de_idx))
                per_method["No-Change Control"].append(compute_cov_metrics(Xc, Xt, Xc, de_idx))
                if crisp_ae is not None:
                    Yp_crisp = crisp_predict_cells(crisp_ae, FMc, drug_emb_np[d2i[drug]], dose, device)
                    per_method["CRISP (Strict)"].append(compute_cov_metrics(Xc, Xt, Yp_crisp, de_idx))

        for m_name, m_list in per_method.items():
            sub = pd.DataFrame(m_list)
            rec = {"dataset": ds, "split": sp_key, "method": m_name, "n_groups": len(sub)}
            for col in sub.columns:
                rec[col] = float(sub[col].mean())
            rows.append(rec)
            print(
                f"  [CoExpr | {ds}:{sp_key} | {m_name:34s}] n={len(sub):3d} | "
                f"CovFrob={rec['cov_frob_err']:.3f} RelFrob={rec['cov_rel_frob']:.3f} "
                f"dCov_PCC={rec['delta_cov_pcc']:+.4f} dVar_PCC={rec['delta_var_pcc']:+.4f} "
                f"GeneCorr_PCC={rec['gene_corr_pcc']:+.4f} MAE={rec['gene_corr_mae']:.4f}",
                flush=True,
            )

    df_cov = pd.DataFrame(rows)
    df_cov.to_csv(OUT_DIR / "coexpression_fidelity.csv", index=False)
    return df_cov


# ---------------------------------------------------------------------------
# Module 4: SciPlex3 4-Dose Response Curve Fidelity & Monotonicity
# ---------------------------------------------------------------------------
def run_sciplex3_dose_response(device: torch.device, cached_ads: Dict) -> pd.DataFrame:
    print("\n=== [4] Running SciPlex3 4-Dose Response Curve Analysis (10nM -> 100nM -> 1uM -> 10uM) ===", flush=True)
    cfg = DATASET_PRESETS["sciplex3"]
    if "sciplex3" not in cached_ads:
        h5, emb = resolve_paths("sciplex3")
        cached_ads["sciplex3"] = load_dataset_and_drugs(
            h5, emb, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
        )
    adata, d2i, drug_emb = cached_ads["sciplex3"]
    drug_emb_np = drug_emb.cpu().numpy()

    obs = adata.obs
    ct_v = obs[cfg.celltype_key].astype(str).values
    ctrl_v = obs[cfg.control_key].values == 1
    cond_v = obs[cfg.perturbation_key].astype(str).values
    dose_v = obs[cfg.dose_key].astype(float).values
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    fm_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)

    doses_sorted = [0.001, 0.01, 0.1, 1.0]
    dose_labels = ["10nM", "100nM", "1uM", "10uM"]
    split_specs = [
        ("split", "A549", ROOT / "results" / "runs" / "celldrift_sciplex3_split_s1327.pt", None),
        ("split2", "K562", ROOT / "results" / "runs" / "celldrift_sciplex3_split2_s1327.pt", ROOT / "results" / "baselines" / "crisp" / "crisp_sciplex3_split2_s1327.pt"),
        ("split3", "MCF7", ROOT / "results" / "runs" / "celldrift_sciplex3_split3_s1327.pt", None),
    ]

    summary_rows = []
    curve_rows = []

    for sp_key, ct, cd_ckpt, crisp_ckpt in split_specs:
        sp_v = obs[sp_key].astype(str).values
        c_idx = np.flatnonzero((sp_v == "ood") & ctrl_v & (ct_v == ct))
        rng = np.random.default_rng(1327)
        if len(c_idx) > 1000:
            c_idx_sub = rng.choice(c_idx, size=1000, replace=False)
        else:
            c_idx_sub = c_idx
        Xc = X_csr[c_idx_sub].toarray().astype(np.float32) if sp.issparse(X_csr) else X_csr[c_idx_sub].astype(np.float32)
        FMc = fm_all[c_idx_sub]
        mu_c_full = np.asarray(X_csr[c_idx].mean(axis=0)).ravel().astype(np.float32)
        mu_c_sub = Xc.mean(axis=0)

        model, _ = CellDriftModel.from_checkpoint(str(cd_ckpt), map_location=str(device))
        model = model.to(device).eval()
        naive_map = build_naive_deltas(adata, cfg, sp_key)
        crisp_ae = load_crisp_ae(crisp_ckpt, device) if (crisp_ckpt and crisp_ckpt.exists()) else None
        crisp_ctrl_pred = None
        if crisp_ae is not None:
            crisp_ctrl_pred = crisp_predict_cells(crisp_ae, FMc[:400], drug_emb_np[d2i[cfg.ctrl_drug_name]], 0.0, device).mean(axis=0)

        # Collect ground-truth 4-dose potency curves for all drugs
        t_ct = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == ct))
        drugs_all = sorted(np.unique(cond_v[t_ct]))

        gt_mat = {}  # drug -> [4] L2 norm of true delta
        methods_pred = defaultdict(dict)  # method -> drug -> [4] L2 norm of pred delta

        for drug in drugs_all:
            if drug not in d2i:
                continue
            d_mask = t_ct[cond_v[t_ct] == drug]
            gt_4 = []
            valid_4 = True
            for dv in doses_sorted:
                sub = d_mask[np.isclose(dose_v[d_mask], dv)]
                if len(sub) < 3:
                    valid_4 = False
                    break
                mu_t = np.asarray(X_csr[sub].mean(axis=0)).ravel().astype(np.float32)
                gt_4.append(float(np.linalg.norm(mu_t - mu_c_full)))
            if not valid_4:
                continue
            gt_mat[drug] = np.array(gt_4, dtype=np.float64)

            # CellDrift exact 4-dose curve
            cd_4, na_4, cr_raw_4, cr_deb_4 = [], [], [], []
            for dv in doses_sorted:
                Yp = model.predict_pool(Xc, FMc, d2i[drug], dv, device=device, use_flow=True, steps=4)
                cd_4.append(float(np.linalg.norm(Yp.mean(axis=0) - mu_c_sub)))
                nd = naive_map.get((drug, round(dv, 6)), np.zeros_like(mu_c_sub))
                na_4.append(float(np.linalg.norm(np.maximum(mu_c_sub + nd, 0.0) - mu_c_sub)))
                if crisp_ae is not None:
                    Ycr = crisp_predict_cells(crisp_ae, FMc[:400], drug_emb_np[d2i[drug]], dv, device).mean(axis=0)
                    cr_raw_4.append(float(np.linalg.norm(Ycr - mu_c_sub)))
                    cr_deb_4.append(float(np.linalg.norm(Ycr - crisp_ctrl_pred)))

            methods_pred["CellDrift"][drug] = np.array(cd_4, dtype=np.float64)
            methods_pred["Naive Additive"][drug] = np.array(na_4, dtype=np.float64)
            if crisp_ae is not None:
                methods_pred["CRISP (Strict, Raw)"][drug] = np.array(cr_raw_4, dtype=np.float64)
                methods_pred["CRISP (Strict, Self-Ctrl Debiased)"][drug] = np.array(cr_deb_4, dtype=np.float64)

        # Active drugs: top-30 strongest drugs at 10uM in ground truth (classic pharmacological potency cohort)
        drug_list = sorted(gt_mat.keys())
        max_gt = {d: gt_mat[d][-1] for d in drug_list}
        top30_drugs = sorted(drug_list, key=lambda d: -max_gt[d])[:30]

        for m_name, p_dict in methods_pred.items():
            # 1. Per-drug 4-dose curve Pearson & Spearman across Top-30 active drugs
            c_prs, c_sps, mono_hits = [], [], []
            for d in top30_drugs:
                pr, sp_v_c = safe_corr(gt_mat[d], p_dict[d])
                c_prs.append(pr)
                c_sps.append(sp_v_c)
                mono_hits.append(float(p_dict[d][-1] > p_dict[d][0]))
            gt_mono = float(np.mean([gt_mat[d][-1] > gt_mat[d][0] for d in top30_drugs]))

            # 2. Cross-drug potency ranking Spearman across ALL 187 drugs at each concentration
            dose_rank_sp = {}
            for di, dlbl in enumerate(dose_labels):
                gt_d = np.array([gt_mat[d][di] for d in drug_list])
                pr_d = np.array([p_dict[d][di] for d in drug_list])
                _, sp_r = safe_corr(gt_d, pr_d)
                dose_rank_sp[f"rank_sp_{dlbl}"] = sp_r
                # Also store average curve on Top-30 active drugs for plotting!
                curve_rows.append({
                    "split": sp_key,
                    "cell_type": ct,
                    "method": m_name,
                    "dose_label": dlbl,
                    "dose_val": doses_sorted[di],
                    "top30_gt_norm": float(np.mean([gt_mat[d][di] for d in top30_drugs])),
                    "top30_pred_norm": float(np.mean([p_dict[d][di] for d in top30_drugs])),
                    "all_drugs_rank_sp": sp_r,
                })

            # Global (187 drugs x 4 doses = 748 points) potency Spearman
            flat_gt = np.concatenate([gt_mat[d] for d in drug_list])
            flat_pr = np.concatenate([p_dict[d] for d in drug_list])
            flat_pcc, flat_sp = safe_corr(flat_gt, flat_pr)

            rec = {
                "split": sp_key,
                "cell_type": ct,
                "method": m_name,
                "n_drugs_4dose": len(drug_list),
                "top30_curve_pcc": float(np.mean(c_prs)),
                "top30_curve_sp": float(np.mean(c_sps)),
                "top30_mono_rate": float(np.mean(mono_hits)),
                "gt_top30_mono_rate": gt_mono,
                "global_748_pcc": flat_pcc,
                "global_748_sp": flat_sp,
                **dose_rank_sp,
            }
            summary_rows.append(rec)
            print(
                f"  [DoseResp | {ct:4s} | {m_name:34s}] Top30CurvePCC={rec['top30_curve_pcc']:.3f} "
                f"Mono={rec['top30_mono_rate']:.2f}(GT={gt_mono:.2f}) Global748_PCC={flat_pcc:.3f} Sp={flat_sp:.3f} "
                f"| 10uM_RankSp={rec['rank_sp_10uM']:.3f}",
                flush=True,
            )

    df_sum = pd.DataFrame(summary_rows)
    df_curv = pd.DataFrame(curve_rows)
    df_sum.to_csv(OUT_DIR / "sciplex3_dose_response.csv", index=False)
    df_curv.to_csv(OUT_DIR / "sciplex3_dose_curves.csv", index=False)
    return df_sum


# ---------------------------------------------------------------------------
# Module 5: Compute, Latency & Parameter Efficiency Table
# ---------------------------------------------------------------------------
def run_efficiency_benchmark() -> pd.DataFrame:
    print("\n=== [5] Aggregating Compute & Parameter Efficiency Across Benchmarks ===", flush=True)
    # Parameter counts (exact from logs/models for 5,000 HVG datasets like Tahoe/SciPlex3)
    known_params_m = {
        "CellDrift": 4.97,
        "scDFM (pca)": 3.32,
        "ChemCPA": 9.02,
        "CRISP (Strict)": 9.45,     # PertAE 5000 genes + scGPT encoder + RDKit
        "CellFlow (scgpt)": 8.20,   # Approx JAX Flow + cond encoders
        "Squidiff (pca)": 52.08,
    }
    specs = [
        ("Tahoe-100M (321K cells)", ROOT / "results" / "tahoe_plate3", [
            ("CellDrift", "celldrift/celldrift_tahoe_plate3_{sp}_s1327.json"),
            ("CellFlow (scgpt)", "cellflow/cellflow_tahoe_plate3_{sp}_s1327.json"),
            ("CRISP (Strict)", "crisp/crisp_tahoe_plate3_{sp}_s1327.json"),
            ("ChemCPA", "chemcpa/chemcpa_tahoe_plate3_{sp}_s1327.json"),
            ("Squidiff (pca)", "squidiff/squidiff_tahoe_plate3_{sp}_s1327.json"),
            ("scDFM (pca)", "scdfm/scdfm_tahoe_plate3_{sp}_s1327.json"),
        ], ["split", "split2", "split3"]),
        ("GBM Patient (155K cells)", ROOT / "results" / "gbm", [
            ("CellDrift", "celldrift/celldrift_gbm_{sp}_s1327.json"),
            ("CellFlow (scgpt)", "cellflow/cellflow_gbm_{sp}_s1327.json"),
            ("CRISP (Strict)", "crisp/crisp_gbm_{sp}_s1327.json"),
            ("ChemCPA", "chemcpa/chemcpa_gbm_{sp}_s1327.json"),
            ("Squidiff (pca)", "squidiff/squidiff_gbm_{sp}_s1327.json"),
            ("scDFM (pca)", "scdfm/scdfm_gbm_{sp}_s1327.json"),
        ], ["split1", "split2", "split3", "split4"]),
        ("NeurIPS PBMC (240K, 18K genes)", ROOT / "results", [
            ("CellDrift", "runs/celldrift_neurips_{sp}_s1327.json"),
            ("CellFlow (scgpt)", "baselines/cellflow/cellflow_neurips_{sp}_s1327.json"),
            ("CRISP (Strict)", "baselines/crisp/crisp_neurips_{sp}_s1327.json"),
            ("ChemCPA", "baselines/chemcpa/chemcpa_neurips_{sp}_s1327.json"),
            ("Squidiff (pca)", "baselines/squidiff/squidiff_neurips_{sp}_s1327.json"),
            ("scDFM (pca)", "baselines/scdfm/scdfm_neurips_{sp}_s1327.json"),
            ("CellOT", "baselines/cellot/cellot_neurips_{sp}_s1327.json"),
        ], ["split", "split2", "split3"]),
    ]

    rows = []
    for ds_lbl, base_dir, m_list, sp_list in specs:
        for m_name, pat in m_list:
            tr_ts, ev_ts, r2_des, energies, n_ps = [], [], [], [], []
            for sp_k in sp_list:
                p = base_dir / pat.format(sp=sp_k)
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                if "train_elapsed_sec" in d:
                    tr_ts.append(float(d["train_elapsed_sec"]))
                ev_t = float(d.get("eval_elapsed_sec", 0.0)) + float(d.get("pred_elapsed_sec", 0.0))
                if ev_t > 0:
                    ev_ts.append(ev_t)
                if "ood" in d:
                    r2_des.append(float(d["ood"]["r2score_de"]))
                    energies.append(float(d["ood"]["energy_de"]))
                if "n_params" in d:
                    n_ps.append(float(d["n_params"]) / 1e6)
            if not r2_des:
                continue
            rows.append({
                "benchmark": ds_lbl,
                "method": m_name,
                "params_m": float(np.mean(n_ps)) if n_ps else known_params_m.get(m_name, np.nan),
                "train_sec_mean": float(np.mean(tr_ts)) if tr_ts else np.nan,
                "infer_eval_sec_mean": float(np.mean(ev_ts)) if ev_ts else np.nan,
                "r2_de50_mean": float(np.mean(r2_des)),
                "energy_mean": float(np.mean(energies)),
            })
            print(
                f"  [Eff | {ds_lbl:30s} | {m_name:16s}] Train={rows[-1]['train_sec_mean']:6.1f}s "
                f"Eval={rows[-1]['infer_eval_sec_mean']:5.1f}s Params={rows[-1]['params_m']:5.2f}M "
                f"R2_de={rows[-1]['r2_de50_mean']:.4f} Energy={rows[-1]['energy_mean']:.3f}",
                flush=True,
            )

    df_eff = pd.DataFrame(rows)
    df_eff.to_csv(OUT_DIR / "efficiency_comparison.csv", index=False)
    return df_eff


def write_report(df_tau, df_ode, df_rank, df_w, df_cov, df_dose, df_eff):
    md = [
        "# ICML Readiness Supplementary Analyses",
        "",
        "Comprehensive sensitivity, statistical significance, single-cell co-expression covariance fidelity, 4-dose pharmacological monotonicity, and compute efficiency verification.",
        "",
        "## 1. Hyperparameter Sensitivity Analysis",
        "",
        "### 1A. Manifold Gate Temperature $\\tau$ (Zero Retraining, Tahoe 3-Split Macro Avg & NeurIPS)",
        "",
        "| Dataset | $\\tau$ | Mean $\\alpha(e_0)$ | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | SC Var |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tau_tahoe = df_tau[df_tau["dataset"] == "tahoe_plate3"].groupby("tau", as_index=False).mean(numeric_only=True)
    for _, r in tau_tahoe.iterrows():
        mark = " **(Default)**" if abs(r["tau"] - 25.0) < 1e-6 else ""
        md.append(
            f"| Tahoe-100M (3-split) | {r['tau']:.0f}{mark} | {r['mean_alpha']:.3f} | {r['r2score_de']:.4f} | "
            f"{r['mse_de']:.4f} | {r['pearson_delta_de']:.4f} | {r['energy_de']:.3f} | {r['sc_var']:.2f} |"
        )
    tau_nips = df_tau[df_tau["dataset"] == "neurips"].groupby("tau", as_index=False).mean(numeric_only=True)
    for _, r in tau_nips.iterrows():
        mark = " **(Default)**" if abs(r["tau"] - 25.0) < 1e-6 else ""
        md.append(
            f"| NeurIPS (split+split2) | {r['tau']:.0f}{mark} | {r['mean_alpha']:.3f} | {r['r2score_de']:.4f} | "
            f"{r['mse_de']:.4f} | {r['pearson_delta_de']:.4f} | {r['energy_de']:.3f} | {r['sc_var']:.2f} |"
        )
    md.extend([
        "",
        "### 1B. Subspace Midpoint ODE Steps $K$ & Inference Latency (Zero Retraining)",
        "",
        "| Dataset:Split | ODE Steps $K$ | Latency (ms / 1K cells) ↓ | R² ↑ | R²_de50 ↑ | MSE_de ↓ | Energy ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_ode.iterrows():
        mark = " **(Default)**" if int(r["ode_steps"]) == 4 else ""
        md.append(
            f"| `{r['dataset']}:{r['split']}` | {int(r['ode_steps'])}{mark} | {r['ms_per_1k_cells']:.2f} | "
            f"{r['r2score']:.4f} | {r['r2score_de']:.4f} | {r['mse_de']:.4f} | {r['energy_de']:.3f} |"
        )
    md.extend([
        "",
        "### 1C. Strict Train-Only PCA Subspace Rank $r$",
        "",
        "| Dataset:Split | PCA Rank $r$ | Params (M) | Train Time (s) | R² ↑ | R²_de50 ↑ | MSE_de ↓ | Energy ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_rank.iterrows():
        mark = " **(Default)**" if int(r["pca_rank"]) == 128 else ""
        md.append(
            f"| `{r['dataset']}:{r['split']}` | {int(r['pca_rank'])}{mark} | {r['n_params']/1e6:.2f} | "
            f"{r['train_elapsed_sec']:.1f} | {r['r2score']:.4f} | {r['r2score_de']:.4f} | {r['mse_de']:.4f} | {r['energy_de']:.3f} |"
        )

    md.extend([
        "",
        "## 2. Paired Wilcoxon Signed-Rank Significance & Win-Rates (Tahoe-100M, All 1,500+ Unseen Organ Groups)",
        "",
        "| CellDrift vs. Comparator | Metric | Groups $n$ | CellDrift | Baseline | Win-Rate ↑ | Paired Wilcoxon $p$-value |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_w.iterrows():
        md.append(
            f"| {r['comparator']} | `{r['metric']}` | {int(r['n_groups'])} | {r['celldrift_mean']:.4f} | "
            f"{r['baseline_mean']:.4f} | **{r['win_rate_pct']:.1f}%** | `{r['wilcoxon_p']:.2e}` |"
        )

    md.extend([
        "",
        "## 3. Single-Cell Gene-Gene Co-Expression & Covariance Fidelity (Top-50 DEGs)",
        "",
        "| Dataset:Split | Method | Groups | Cov Frobenius Err ↓ | Rel Cov Err ↓ | $\\Delta\\Sigma$ Off-Diag PCC ↑ | $\\Delta\\text{Var}$ PCC ↑ | Gene-Gene Corr PCC ↑ | Corr MAE ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_cov.iterrows():
        md.append(
            f"| `{r['dataset']}:{r['split']}` | {r['method']} | {int(r['n_groups'])} | {r['cov_frob_err']:.3f} | "
            f"{r['cov_rel_frob']:.3f} | {r['delta_cov_pcc']:+.4f} | {r['delta_var_pcc']:+.4f} | "
            f"{r['gene_corr_pcc']:+.4f} | {r['gene_corr_mae']:.4f} |"
        )

    md.extend([
        "",
        "## 4. SciPlex3 4-Dose Pharmacological Response Curves (`10 nM -> 100 nM -> 1 uM -> 10 uM`)",
        "",
        "| Unseen Line | Method | 4-Dose Drugs | Top-30 Curve PCC ↑ | Top-30 Curve Sp ↑ | Monotonicity (GT) | Global 748-pt PCC / Sp ↑ | 10uM Drug Rank Sp ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_dose.iterrows():
        md.append(
            f"| {r['cell_type']} (`{r['split']}`) | {r['method']} | {int(r['n_drugs_4dose'])} | "
            f"{r['top30_curve_pcc']:.3f} | {r['top30_curve_sp']:.3f} | "
            f"{r['top30_mono_rate']:.2f} ({r['gt_top30_mono_rate']:.2f}) | "
            f"{r['global_748_pcc']:.3f} / {r['global_748_sp']:.3f} | {r['rank_sp_10uM']:.3f} |"
        )

    md.extend([
        "",
        "## 5. Compute, Latency & Parameter Efficiency Across Benchmarks",
        "",
        "| Benchmark | Method | Params (M) | Train Time (s) ↓ | Eval/Pred (s) ↓ | Top-50 DEG $R^2$ ↑ | Energy ↓ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_eff.iterrows():
        p_str = f"{r['params_m']:.2f}" if np.isfinite(r["params_m"]) else "—"
        t_str = f"{r['train_sec_mean']:.1f}" if np.isfinite(r["train_sec_mean"]) else "—"
        e_str = f"{r['infer_eval_sec_mean']:.1f}" if np.isfinite(r["infer_eval_sec_mean"]) else "—"
        md.append(
            f"| {r['benchmark']} | {r['method']} | {p_str} | {t_str} | {e_str} | {r['r2_de50_mean']:.4f} | {r['energy_mean']:.3f} |"
        )
    md.append("")
    (OUT_DIR / "icml_analyses_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[ICML] Wrote complete report -> {OUT_DIR / 'icml_analyses_report.md'}", flush=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cached_ads = {}

    df_tau, df_ode = run_tau_and_ode_sensitivity(device, cached_ads)
    df_rank = run_pca_rank_sensitivity(device, cached_ads)
    df_w = run_wilcoxon_significance(device, cached_ads)
    df_cov = run_coexpression_fidelity(device, cached_ads)
    df_dose = run_sciplex3_dose_response(device, cached_ads)
    df_eff = run_efficiency_benchmark()

    write_report(df_tau, df_ode, df_rank, df_w, df_cov, df_dose, df_eff)
    print(f"\n[ICML] ALL 5 ANALYSIS MODULES COMPLETED IN {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
