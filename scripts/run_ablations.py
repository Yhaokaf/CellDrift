#!/usr/bin/env python3
"""Comprehensive Core Component Ablation Suite for CellDrift.

Systematically isolates EVERY architectural component of CellDrift under strict zero-shot
evaluation (zero OOD control leakage, identical seed 1327, identical evaluator + 5-protocol CleanDEG):
  1. full                 : Complete CellDrift (ood_tau=25, exact_mean_transport, 4-step subspace flow, X_scGPT, 2-stage)
  2. wo_manifold_gate     : Disables manifold distance gating (ood_tau=0 -> alpha == 1.0)
  3. wo_subspace_flow     : Disables Branch B PCA Subspace Conditional Flow Matching (use_flow=False, anchor only)
  4. wo_exact_mean        : Replaces exact_mean_transport with naive ReLU(x0 + delta) + flow (exposes Jensen inflation)
  5. wo_scfm_pca          : Replaces X_scGPT with strict train-only 512-dim (or rank-capped) PCA cell embeddings
  6. wo_cell_spec_branch  : Disables FiLM cell-specific delta_spec branch (Stage-1 shared_head only, alpha == 0)
  7. wo_two_stage         : Removes Stage-1 shared warmup (stage1_steps=0, stage2_steps=3000 joint training)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from celldrift import (  # noqa: E402
    CellDriftModel,
    CellDriftTrainer,
    CleanDEGAuditor,
    DATASET_PRESETS,
    PerturbationEvaluator,
    StrictZeroShotSampler,
    TrainConfig,
    compute_manifold_centroids,
    fit_train_pca,
    load_dataset_and_drugs,
)
from celldrift.data import infer_ood_cell_types  # noqa: E402
from celldrift.utils import save_json, set_seed  # noqa: E402


ABLATION_VARIANTS = (
    "full",
    "wo_manifold_gate",
    "wo_subspace_flow",
    "wo_exact_mean",
    "wo_scfm_pca",
    "wo_cell_spec_branch",
    "wo_two_stage",
)

VARIANT_LABELS = {
    "full": "CellDrift (Full)",
    "wo_manifold_gate": "w/o Manifold Gate (τ=0)",
    "wo_subspace_flow": "w/o Subspace Flow",
    "wo_exact_mean": "w/o Exact-Mean Transport",
    "wo_scfm_pca": "w/o scGPT (Train-Only PCA)",
    "wo_cell_spec_branch": "w/o Cell-Specific FiLM",
    "wo_two_stage": "w/o Two-Stage Warmup",
}


def resolve_paths(dataset: str) -> Tuple[str, str]:
    cfg = DATASET_PRESETS[dataset]
    bases = [ROOT / "data", ROOT / "data" / "tahoe100m", Path("/home1/lihx/CRISP/data")]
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
        raise FileNotFoundError(f"Missing data files for {dataset}: h5={h5}, emb={emb}")
    return h5, emb


def build_strict_train_pca_fm(adata, cfg, split_key: str, dim: int = 512, seed: int = 1327) -> np.ndarray:
    """Replace X_scGPT with strict train-only PCA cell embeddings (zero OOD leakage)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sp_vals = adata.obs[split_key].astype(str).values
    cts = adata.obs[cfg.celltype_key].astype(str).values
    ood_cts = infer_ood_cell_types(adata, cfg, split_key)
    tr_pos = np.flatnonzero((sp_vals == "train") & (~np.isin(cts, list(ood_cts))))
    if len(tr_pos) > 30000:
        tr_pos = rng.choice(tr_pos, size=30000, replace=False)

    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    X_fit = X_csr[tr_pos].toarray().astype(np.float32) if sp.issparse(X_csr) else X_csr[tr_pos].astype(np.float32)
    mu = X_fit.mean(axis=0, keepdims=True)
    k = min(dim, X_fit.shape[1] - 1, len(tr_pos) - 1)
    _, _, Vt = randomized_svd(X_fit - mu, n_components=k, n_iter=4, random_state=seed)
    V = Vt.T.astype(np.float32)  # [G, k]

    N = adata.shape[0]
    out = np.zeros((N, dim), dtype=np.float32)
    chunk = 16384
    for st in range(0, N, chunk):
        ed = min(st + chunk, N)
        blk = X_csr[st:ed].toarray().astype(np.float32) if sp.issparse(X_csr) else X_csr[st:ed].astype(np.float32)
        proj = (blk - mu) @ V
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        out[st:ed, :k] = proj / np.maximum(norms, 1e-8)
    print(f"  [w/o scGPT] Built strict train-only PCA-{k} FM replacement in {time.time() - t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def predict_pool_direct_relu(
    model: CellDriftModel,
    X_c: np.ndarray,
    FM_c: np.ndarray,
    drug_id: int,
    dose: float,
    device: torch.device,
    use_flow: bool = True,
    steps: int = 4,
    batch_size: int = 512,
) -> np.ndarray:
    """Ablation predictor replacing exact_mean_transport with direct ReLU(x0 + delta) + exact same ODE flow."""
    model.eval()
    X_t = torch.from_numpy(np.asarray(X_c, dtype=np.float32)).to(device)
    FM_t = torch.from_numpy(np.asarray(FM_c, dtype=np.float32)).to(device)
    N = X_t.shape[0]
    mu0 = X_t.mean(dim=0, keepdim=True)

    deltas, h_ints, alphas = [], [], []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        n = ed - st
        dl, hi, al = model.encode(
            FM_t[st:ed],
            torch.full((n,), drug_id, dtype=torch.long, device=device),
            torch.full((n,), float(dose), dtype=torch.float32, device=device),
            is_ctrl=None,
            stage1_shared_only=False,
        )
        deltas.append(dl)
        h_ints.append(hi)
        alphas.append(al)

    delta_pool = torch.cat(deltas, dim=0).mean(dim=0, keepdim=True)
    h_all = torch.cat(h_ints, dim=0)
    a_all = torch.cat(alphas, dim=0)

    ode_steps = steps or model.ode_steps
    dt = 1.0 / float(ode_steps)
    outs = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        x0 = X_t[st:ed]
        # Naive per-cell additive + ReLU instead of exact_mean_transport (exposes Jensen inflation!)
        x_anc = F.relu(x0 + delta_pool)
        if not use_flow:
            outs.append(x_anc)
            continue

        h_b = h_all[st:ed]
        a_b = a_all[st:ed]
        B = ed - st
        z0 = (x0 - mu0) @ model.pca_basis
        z_anc = (x_anc - mu0) @ model.pca_basis
        z_cur = z0.clone()
        dz_refine = torch.zeros_like(z0)
        base_z = z_anc - z0

        for s in range(ode_steps):
            ts = torch.full((B,), s * dt, device=device, dtype=x0.dtype)
            v1 = a_b * model.subspace_vel(torch.cat([z_cur, h_b, model.time_emb(ts)], dim=-1))
            tm = torch.full((B,), (s + 0.5) * dt, device=device, dtype=x0.dtype)
            z_mid = z_cur + 0.5 * dt * (base_z + v1)
            v2 = a_b * model.subspace_vel(torch.cat([z_mid, h_b, model.time_emb(tm)], dim=-1))
            z_cur = z_cur + dt * (base_z + v2)
            dz_refine = dz_refine + dt * v2

        outs.append(F.relu(x_anc + dz_refine @ model.pca_basis.T))

    return torch.cat(outs, dim=0).cpu().numpy().astype(np.float32)


@torch.no_grad()
def predict_pool_shared_only(
    model: CellDriftModel,
    X_c: np.ndarray,
    FM_c: np.ndarray,
    drug_id: int,
    dose: float,
    device: torch.device,
    use_flow: bool = False,
    steps: int = 0,
    batch_size: int = 512,
) -> np.ndarray:
    """Ablation predictor using ONLY Stage-1 shared_head (alpha == 0, no FiLM cell-specific delta_spec)."""
    from celldrift.transport import exact_mean_transport

    model.eval()
    X_t = torch.from_numpy(np.asarray(X_c, dtype=np.float32)).to(device)
    FM_t = torch.from_numpy(np.asarray(FM_c, dtype=np.float32)).to(device)
    N = X_t.shape[0]
    mu0 = X_t.mean(dim=0, keepdim=True)

    deltas = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        n = ed - st
        dl, _, _ = model.encode(
            FM_t[st:ed],
            torch.full((n,), drug_id, dtype=torch.long, device=device),
            torch.full((n,), float(dose), dtype=torch.float32, device=device),
            is_ctrl=None,
            stage1_shared_only=True,
        )
        deltas.append(dl)
    delta_pool = torch.cat(deltas, dim=0).mean(dim=0, keepdim=True)
    mu_hat = F.relu(mu0 + delta_pool)

    outs = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        outs.append(exact_mean_transport(X_t[st:ed], mu0, mu_hat))
    return torch.cat(outs, dim=0).cpu().numpy().astype(np.float32)


def run_ablation_suite(dataset: str, split: str, variants: List[str], out_dir: Path, seed: int, device_str: str):
    cfg = DATASET_PRESETS[dataset]
    h5ad_path, drug_emb_path = resolve_paths(dataset)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    adata, d2i, drug_emb = load_dataset_and_drugs(
        h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    orig_fm = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32).copy()

    # Pre-build evaluator, sampler, centroids, pca_basis for standard scGPT variants
    evaluator_std = PerturbationEvaluator(adata, cfg=cfg, split_key=split, device=str(device))
    auditor_std = CleanDEGAuditor(evaluator_std)
    pca_basis = fit_train_pca(adata, cfg=cfg, split_key=split, rank=128, strict_ood=True, seed=seed)
    centroids_std = compute_manifold_centroids(adata, cfg=cfg, split_key=split, strict_ood=True)

    # Train base Full model ONCE and reuse it for inference-only ablations (`wo_manifold_gate`,
    # `wo_subspace_flow`, `wo_exact_mean`, `wo_cell_spec_branch`) — exact controlled comparison!
    base_model = None
    base_train_stats = None

    def get_base_model():
        nonlocal base_model, base_train_stats
        if base_model is None:
            # Reuse saved seed-matched checkpoint if available (exact match, saves ~2 min/split!)
            ckpt_cands = [
                ROOT / "results" / "runs" / f"celldrift_{dataset}_{split}_s{seed}.pt",
                ROOT / "results" / "tahoe_plate3" / "celldrift" / f"celldrift_{dataset}_{split}_s{seed}.pt",
            ]
            for ck in ckpt_cands:
                if ck.exists():
                    base_model, _ = CellDriftModel.from_checkpoint(str(ck), map_location=str(device))
                    base_model = base_model.to(device).eval()
                    base_train_stats = {"reused_checkpoint": str(ck)}
                    print(f"  [AblationBase] Loaded existing checkpoint {ck}", flush=True)
                    return base_model, base_train_stats
            set_seed(seed)
            sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=split, strict_ood=True, seed=seed)
            base_model = CellDriftModel(
                num_genes=adata.shape[1],
                num_drugs=len(d2i),
                drug_emb_matrix=drug_emb,
                train_centroids=centroids_std,
                pca_basis=pca_basis,
                ood_tau=25.0,
            ).to(device)
            trainer = CellDriftTrainer(base_model, cfg=TrainConfig(stage1_steps=500, stage2_steps=2500), device=device)
            base_train_stats = trainer.fit(sampler, run_label=f"AblationBase [{dataset}:{split}]")
        return base_model, base_train_stats

    out_dir.mkdir(parents=True, exist_ok=True)

    for var in variants:
        out_json = out_dir / f"ablation_{var}_{dataset}_{split}_s{seed}.json"
        if out_json.exists():
            print(f"[SKIP] {out_json} already exists.", flush=True)
            continue
        print(f"\n>>> Running ablation [{var}] on {dataset}:{split}", flush=True)
        t0 = time.time()

        if var in ("full", "wo_manifold_gate", "wo_subspace_flow", "wo_exact_mean", "wo_cell_spec_branch"):
            model, tr_stats = get_base_model()
            ev, aud = evaluator_std, auditor_std
            orig_tau = model.ood_tau
            if var == "wo_manifold_gate":
                model.ood_tau = 0.0
            else:
                model.ood_tau = 25.0

            if var == "full" or var == "wo_manifold_gate":
                def pred_fn(X_c, FM_c, drug, dose, ct):
                    return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)
                clean_audit = aud.audit_model(model, d2i, use_flow=True, steps=4)
            elif var == "wo_subspace_flow":
                def pred_fn(X_c, FM_c, drug, dose, ct):
                    return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=False, steps=0)
                clean_audit = aud.audit_model(model, d2i, use_flow=False, steps=0)
            elif var == "wo_exact_mean":
                def pred_fn(X_c, FM_c, drug, dose, ct):
                    return predict_pool_direct_relu(model, X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)
                def _aud_fn(pool, drug, dose, ct):
                    Y_np = pred_fn(pool["X_full"].cpu().numpy(), pool["FM_full"].cpu().numpy(), drug, dose, ct)
                    Y = torch.from_numpy(Y_np).to(device)
                    Ys = Y[pool["sub_idx"]]
                    return Y.mean(0).cpu().numpy(), Ys.std(0, unbiased=False).cpu().numpy(), Ys
                clean_audit = aud.audit_predictor(_aud_fn)
            elif var == "wo_cell_spec_branch":
                def pred_fn(X_c, FM_c, drug, dose, ct):
                    return predict_pool_shared_only(model, X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)
                def _aud_fn(pool, drug, dose, ct):
                    Y_np = pred_fn(pool["X_full"].cpu().numpy(), pool["FM_full"].cpu().numpy(), drug, dose, ct)
                    Y = torch.from_numpy(Y_np).to(device)
                    Ys = Y[pool["sub_idx"]]
                    return Y.mean(0).cpu().numpy(), Ys.std(0, unbiased=False).cpu().numpy(), Ys
                clean_audit = aud.audit_predictor(_aud_fn)

            summary, _ = ev.evaluate(pred_fn, splits=("ood",))
            model.ood_tau = orig_tau

        elif var == "wo_two_stage":
            set_seed(seed)
            sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=split, strict_ood=True, seed=seed)
            m_joint = CellDriftModel(
                num_genes=adata.shape[1],
                num_drugs=len(d2i),
                drug_emb_matrix=drug_emb,
                train_centroids=centroids_std,
                pca_basis=pca_basis,
                ood_tau=25.0,
            ).to(device)
            trainer = CellDriftTrainer(m_joint, cfg=TrainConfig(stage1_steps=0, stage2_steps=3000), device=device)
            tr_stats = trainer.fit(sampler, run_label=f"AblationJoint [{dataset}:{split}]")
            def pred_fn(X_c, FM_c, drug, dose, ct):
                return m_joint.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)
            summary, _ = evaluator_std.evaluate(pred_fn, splits=("ood",))
            clean_audit = auditor_std.audit_model(m_joint, d2i, use_flow=True, steps=4)

        elif var == "wo_scfm_pca":
            set_seed(seed)
            pca_fm = build_strict_train_pca_fm(adata, cfg, split, dim=512, seed=seed)
            adata.obsm[cfg.fm_key] = pca_fm
            ev_pca = PerturbationEvaluator(adata, cfg=cfg, split_key=split, device=str(device))
            aud_pca = CleanDEGAuditor(ev_pca)
            sampler_pca = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=split, strict_ood=True, seed=seed)
            centroids_pca = compute_manifold_centroids(adata, cfg=cfg, split_key=split, strict_ood=True)
            m_pca = CellDriftModel(
                num_genes=adata.shape[1],
                num_drugs=len(d2i),
                drug_emb_matrix=drug_emb,
                train_centroids=centroids_pca,
                pca_basis=pca_basis,
                ood_tau=25.0,
            ).to(device)
            trainer = CellDriftTrainer(m_pca, cfg=TrainConfig(stage1_steps=500, stage2_steps=2500), device=device)
            tr_stats = trainer.fit(sampler_pca, run_label=f"AblationNoScGPT [{dataset}:{split}]")
            def pred_fn(X_c, FM_c, drug, dose, ct):
                return m_pca.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)
            summary, _ = ev_pca.evaluate(pred_fn, splits=("ood",))
            clean_audit = aud_pca.audit_model(m_pca, d2i, use_flow=True, steps=4)
            adata.obsm[cfg.fm_key] = orig_fm

        summary.update(tr_stats)
        summary["clean_deg_audit"] = clean_audit
        summary["variant"] = var
        summary["method"] = VARIANT_LABELS[var]
        summary["dataset"] = dataset
        summary["split"] = split
        summary["seed"] = seed
        save_json(summary, str(out_json))
        o = summary["ood"]
        up = clean_audit["protocols"]["upreg_25"]
        print(
            f"  [DONE {var:20s}] ({time.time() - t0:.1f}s) | "
            f"R2={o['r2score']:.4f} R2_de={o['r2score_de']:.4f} MSE_de={o['mse_de']:.4f} "
            f"PrD_de={o['pearson_delta_de']:.4f} Energy={o['energy_de']:.3f} SCVar={o['var_ratio_all_med']:.2f} "
            f"Up25_PrD={up['p_d_de']:+.4f}",
            flush=True,
        )


def parse_args():
    ap = argparse.ArgumentParser(description="Run CellDrift component ablations.")
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--variants", nargs="+", default=list(ABLATION_VARIANTS), choices=list(ABLATION_VARIANTS))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ablations"))
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablation_suite(args.dataset, args.split, args.variants, Path(args.out_dir), args.seed, args.device)
