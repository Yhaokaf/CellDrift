#!/usr/bin/env python3
"""Cross-Platform Zero-Shot Transfer Benchmark on PBMC-Bench (9 Sequencing Technologies).

Zero retraining! Applies saved NeurIPS-trained checkpoints directly to PBMC-Bench
(`pbmc_bench_pp_all.h5ad`, 31,021 cells across 9 sequencing protocols:
10x v3, 10x v2, 10x v2 A/B, Drop-seq, inDrops, Seq-Well, CEL-Seq2, Smart-seq2)
using `X_scGPT_blood` (cosine similarity 0.9632 with NeurIPS `X_scGPT`).

Evaluates BOTH:
  1. Strict Unseen-Cell-Type + Cross-Platform Zero-Shot (all 3 NeurIPS splits):
       - split  : CD14+ monocyte, CD16+ monocyte -> NeurIPS Myeloid cells (CellDrift vs CRISP Official vs Naive Additive)
       - split2 : B cell -> B cells; CD4+ T cell -> T cells CD4+ (CellDrift vs CRISP Strict vs CRISP Official vs Naive Additive)
       - split3 : Natural killer cell -> NK cells; Cytotoxic T cell -> T cells CD8+ (CellDrift vs Naive Additive)
  2. Exact CRISP Tutorial Protocol (`nips_split` model on cross-platform NK / B / CD4+ T / CD8+ T cells):
       - CellDrift (`split`) vs CRISP Official (`nips_split_model.pt`) vs Naive Additive
  3. Fair CRISP Dual Evaluation:
       - Official CRISP notebook formula: `yp_delta = yp_drug - ctrl_bench`
       - Self-Control Debiased CRISP:     `yp_delta = yp_drug - yp_dmso` (removes cross-platform baseline offset)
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
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/home1/lihx/CellDrift")
CRISP_REPO = Path("/home1/lihx/CRISP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CRISP_REPO) not in sys.path:
    sys.path.insert(0, str(CRISP_REPO))

from celldrift import CellDriftModel, DATASET_PRESETS, load_dataset_and_drugs  # noqa: E402
from celldrift.data import canonicalize_smiles, infer_ood_cell_types  # noqa: E402
from CRISP.model import PertAE  # noqa: E402


PBMC_PATH = ROOT / "data" / "crisp_extra" / "pbmc_bench_pp_all.h5ad"
NIPS_PATH = CRISP_REPO / "data" / "downloaded" / "nips_pp_scFM_resplit.h5ad"
DRUG_PARQ = CRISP_REPO / "data" / "drug_embeddings" / "rdkit2D_embedding_lincs_nips.parquet"
OUT_DIR = ROOT / "results" / "pbmc_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_corr(a: np.ndarray, b: np.ndarray):
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0, 0.0
    p = float(pearsonr(a, b)[0])
    s = float(spearmanr(a, b)[0])
    return (0.0 if np.isnan(p) else p), (0.0 if np.isnan(s) else s)


def compute_delta_metrics(yt_d: np.ndarray, yp_d: np.ndarray, idx_de: np.ndarray, idx_up25: np.ndarray) -> Dict[str, float]:
    td_de, pd_de = yt_d[idx_de], yp_d[idx_de]
    pr_de, sp_de = safe_corr(td_de, pd_de)
    sign_de = float(np.mean(np.sign(td_de) == np.sign(pd_de))) if len(idx_de) > 0 else 0.0
    mse_de = float(np.mean((td_de - pd_de) ** 2)) if len(idx_de) > 0 else 0.0

    # CleanDEG UpReg-25 (strictly positive true delta genes)
    if len(idx_up25) >= 3:
        td_u, pd_u = yt_d[idx_up25], yp_d[idx_up25]
        pr_u, sp_u = safe_corr(td_u, pd_u)
        sign_u = float(np.mean(pd_u > 0.0))
        mse_u = float(np.mean((td_u - pd_u) ** 2))
    else:
        pr_u, sp_u, sign_u, mse_u = np.nan, np.nan, np.nan, np.nan

    return {
        "sign_acc_de": sign_de,
        "pr_delta_de": pr_de,
        "sp_delta_de": sp_de,
        "mse_delta_de": mse_de,
        "up25_sign": sign_u,
        "up25_pr_d": pr_u,
        "up25_sp_d": sp_u,
        "up25_mse": mse_u,
    }


def load_crisp_autoencoder(ckpt_path: Path, device: torch.device) -> PertAE:
    mo = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd, init_args = mo[0], mo[1]
    ae = PertAE(
        **init_args,
        drug_embeddings=torch.nn.Embedding.from_pretrained(sd["drug_embeddings.weight"]),
        device=str(device),
    )
    ae.load_state_dict(sd)
    ae = ae.to(device).eval()
    return ae


@torch.no_grad()
def crisp_predict_mean(
    ae: PertAE,
    fm_np: np.ndarray,
    drug_emb_vec: np.ndarray,
    dose: float,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Predict mean gene expression [G] in NeurIPS gene space using CRISP PertAE."""
    N = len(fm_np)
    # Set deterministic seed per call so CRISP latent sampling is reproducible
    g = torch.Generator(device=device)
    g.manual_seed(1327)
    fm_t = torch.from_numpy(np.asarray(fm_np, dtype=np.float32)).to(device)
    d_vec = torch.from_numpy(np.asarray(drug_emb_vec, dtype=np.float32)).to(device)
    acc = None
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        n = ed - st
        fm_b = fm_t[st:ed]
        out = ae.encoder_FM(fm_b)
        mu = out[:, :ae.hparams["lat_dim"]]
        logvar = torch.relu(out[:, ae.hparams["lat_dim"]:]).clamp(max=10.0)
        eps = torch.randn(mu.shape, generator=g, device=device, dtype=mu.dtype)
        lat_basal = eps * torch.exp(0.5 * logvar) + mu

        d_pre = d_vec.unsqueeze(0).expand(n, -1)
        dos = torch.full((n,), float(dose), dtype=torch.float32, device=device)
        d_emb = ae.compute_drug_embeddings_(drugs_idx=None, dosages=dos, drugs_pre=d_pre)
        lat_tr = torch.cat([lat_basal, d_emb], dim=1)
        pred = ae.decoder(lat_tr)
        s = pred.sum(dim=0)
        acc = s if acc is None else (acc + s)
    return (acc / float(N)).cpu().numpy().astype(np.float32)


@torch.no_grad()
def celldrift_predict_delta(
    model: CellDriftModel,
    fm_np: np.ndarray,
    drug_id: int,
    dose: float,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, float, float]:
    """Predict pool-mean delta [G], mean alpha(e0), and mean cosine distance d_cos."""
    model.eval()
    fm_t = torch.from_numpy(np.asarray(fm_np, dtype=np.float32)).to(device)
    N = len(fm_np)
    d_acc, a_acc, dc_acc = None, 0.0, 0.0
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        n = ed - st
        fm_b = fm_t[st:ed]
        fm_n = torch.nn.functional.normalize(fm_b, p=2, dim=-1)
        sim_max = (fm_n @ model.train_centroids.T).max(dim=-1).values
        dc_acc += float((1.0 - sim_max).clamp(min=0.0).sum().item())
        dl, _, al = model.encode(
            fm_b,
            torch.full((n,), drug_id, dtype=torch.long, device=device),
            torch.full((n,), float(dose), dtype=torch.float32, device=device),
            is_ctrl=None,
            stage1_shared_only=False,
        )
        s = dl.sum(dim=0)
        d_acc = s if d_acc is None else (d_acc + s)
        a_acc += float(al.sum().item())
    return (
        (d_acc / float(N)).cpu().numpy().astype(np.float32),
        a_acc / float(N),
        dc_acc / float(N),
    )


def build_naive_additive_deltas(adata, cfg, split_key: str) -> Dict[str, np.ndarray]:
    """Strict train-only Naive Additive mean shift per drug (averaged over seen cell types)."""
    obs = adata.obs
    sp_v = obs[split_key].astype(str).values
    ct_v = obs[cfg.celltype_key].astype(str).values
    ctrl_v = obs[cfg.control_key].values == 1
    cond_v = obs[cfg.perturbation_key].astype(str).values
    ood_cts = infer_ood_cell_types(adata, cfg, split_key)
    X = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)

    seen_cts = sorted(set(ct_v) - ood_cts)
    ctrl_mu = {}
    for ct in seen_cts:
        idx = np.flatnonzero((sp_v == "train") & ctrl_v & (ct_v == ct))
        if len(idx) > 0:
            ctrl_mu[ct] = np.asarray(X[idx].mean(axis=0)).ravel().astype(np.float32)

    by_drug = defaultdict(list)
    for ct in seen_cts:
        if ct not in ctrl_mu:
            continue
        tr_ct = np.flatnonzero((sp_v == "train") & (~ctrl_v) & (ct_v == ct))
        for drug in np.unique(cond_v[tr_ct]):
            idx = tr_ct[cond_v[tr_ct] == drug]
            if len(idx) >= 3:
                mu_t = np.asarray(X[idx].mean(axis=0)).ravel().astype(np.float32)
                by_drug[str(drug)].append(mu_t - ctrl_mu[ct])

    return {d: np.mean(vs, axis=0).astype(np.float32) for d, vs in by_drug.items()}


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DATASET_PRESETS["neurips"]

    print(f"[PBMC-Bench] Loading NeurIPS & PBMC-Bench on {device}...", flush=True)
    nips, d2i, _ = load_dataset_and_drugs(
        str(NIPS_PATH), str(DRUG_PARQ), perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    pb = sc.read_h5ad(str(PBMC_PATH))
    smile_df = pd.read_parquet(str(DRUG_PARQ))
    parq_idx = set(smile_df.index)
    parq_canon = {canonicalize_smiles(str(k)): k for k in smile_df.index}

    # Resolve SMILES -> RDKit embedding vector per NeurIPS drug
    obs_pairs = nips.obs[[cfg.perturbation_key, cfg.smiles_key]].drop_duplicates(subset=[cfg.perturbation_key])
    drug_to_rdkit = {}
    for _, row in obs_pairs.iterrows():
        d = str(row[cfg.perturbation_key])
        rs = str(row[cfg.smiles_key])
        cs = canonicalize_smiles(rs)
        key = cs if cs in parq_idx else (rs if rs in parq_idx else parq_canon.get(cs))
        if key is not None:
            drug_to_rdkit[d] = smile_df.loc[key].values.astype(np.float32)

    # Align overlapping gene space exactly as in CRISP/tutorials/zeroshot_prediction.ipynb
    pb_gnames = pb.var["gene_name"].astype(str).values
    seen_g = {}
    for i, g in enumerate(pb_gnames):
        if g not in seen_g:
            seen_g[g] = i
    nips_gnames = nips.var_names.astype(str).values
    nips_over_idx, pb_over_idx, over_names = [], [], []
    for ni, g in enumerate(nips_gnames):
        if g in seen_g:
            nips_over_idx.append(ni)
            pb_over_idx.append(seen_g[g])
            over_names.append(g)
    nips_over_idx = np.array(nips_over_idx, dtype=np.int64)
    pb_over_idx = np.array(pb_over_idx, dtype=np.int64)
    over_name_to_pos = {g: i for i, g in enumerate(over_names)}
    print(f"[PBMC-Bench] Overlapping genes: {len(over_names)} / {nips.shape[1]} NeurIPS genes", flush=True)

    # Precompute PBMC-Bench (Method, cell_type) control pools
    pb_X = pb.X.tocsr() if sp.issparse(pb.X) else np.asarray(pb.X, dtype=np.float32)
    pb_fm = np.asarray(pb.obsm["X_scGPT_blood"], dtype=np.float32)
    pb_methods = pb.obs["Method"].astype(str).values
    pb_cts = pb.obs["cell_type"].astype(str).values

    pb_pools = {}
    for meth in sorted(np.unique(pb_methods)):
        for pb_ct in sorted(np.unique(pb_cts)):
            idx = np.flatnonzero((pb_methods == meth) & (pb_cts == pb_ct))
            if len(idx) >= 15:
                mu_b = np.asarray(pb_X[idx].mean(axis=0)).ravel()[pb_over_idx].astype(np.float32)
                pb_pools[(meth, pb_ct)] = {
                    "n_cells": int(len(idx)),
                    "mu_bench": mu_b,
                    "fm": pb_fm[idx],
                }
    print(f"[PBMC-Bench] Prepared {len(pb_pools)} (platform, cell_type) control pools (n>=15)", flush=True)

    # Precompute NeurIPS reference ground-truth deltas per (nips_ct, drug) on overlapping genes
    nips_X = nips.X.tocsr() if sp.issparse(nips.X) else np.asarray(nips.X, dtype=np.float32)
    n_ct = nips.obs[cfg.celltype_key].astype(str).values
    n_ctrl = nips.obs[cfg.control_key].values == 1
    n_cond = nips.obs[cfg.perturbation_key].astype(str).values
    n_dose = nips.obs[cfg.dose_key].astype(float).values
    de_dict = nips.uns[cfg.degs_key]

    nips_ref = {}  # (nips_ct, drug) -> dict(yt_delta, dose, idx_de, idx_up25, n_tr)
    nips_ctrl_mu = {}
    for ct in sorted(np.unique(n_ct)):
        c_idx = np.flatnonzero(n_ctrl & (n_ct == ct))
        nips_ctrl_mu[ct] = np.asarray(nips_X[c_idx].mean(axis=0)).ravel()[nips_over_idx].astype(np.float32)
        t_idx_all = np.flatnonzero((~n_ctrl) & (n_ct == ct))
        for drug in sorted(np.unique(n_cond[t_idx_all])):
            comb = f"{ct}_{drug}"
            if comb not in de_dict or drug not in d2i or drug not in drug_to_rdkit:
                continue
            d_idx = t_idx_all[n_cond[t_idx_all] == drug]
            if len(d_idx) < 10:
                continue
            mu_t = np.asarray(nips_X[d_idx].mean(axis=0)).ravel()[nips_over_idx].astype(np.float32)
            yt_d = mu_t - nips_ctrl_mu[ct]
            de_genes = [over_name_to_pos[g] for g in de_dict[comb] if g in over_name_to_pos]
            if len(de_genes) < 10:
                continue
            idx_de = np.array(de_genes[:50], dtype=np.int64)
            # CleanDEG UpReg-25 on overlapping genes (top 25 strictly upregulated with mu_t > 0.1)
            up_cand = np.flatnonzero((yt_d > 0.05) & (mu_t > 0.1))
            if len(up_cand) >= 5:
                up_order = up_cand[np.argsort(-yt_d[up_cand])[:25]]
            else:
                up_order = np.array([], dtype=np.int64)
            nips_ref[(ct, drug)] = {
                "yt_delta": yt_d,
                "dose": float(np.median(n_dose[d_idx])),
                "idx_de": idx_de,
                "idx_up25": up_order,
                "n_tr": int(len(d_idx)),
            }
    print(f"[PBMC-Bench] Prepared {len(nips_ref)} NeurIPS ground-truth (cell_type, drug) references", flush=True)

    # Define evaluation tasks:
    # Each task: (protocol_name, split_key, [(pb_ct, nips_ct), ...], model_specs)
    eval_specs = [
        # 1. STRICT UNSEEN-CT + CROSS-PLATFORM (split2: B cell & CD4+ T cell unseen!)
        (
            "unseen_split2",
            "split2",
            [("B cell", "B cells"), ("CD4+ T cell", "T cells CD4+")],
            [
                ("CellDrift (Strict)", "celldrift", ROOT / "results" / "runs" / "celldrift_neurips_split2_s1327.pt"),
                ("CRISP (Strict, Official Eval)", "crisp_raw", ROOT / "results" / "baselines" / "crisp" / "crisp_neurips_split2_s1327.pt"),
                ("CRISP (Strict, Self-Ctrl Debiased)", "crisp_debiased", ROOT / "results" / "baselines" / "crisp" / "crisp_neurips_split2_s1327.pt"),
                ("CRISP (Official, Official Eval)", "crisp_raw", CRISP_REPO / "model_weights" / "nips_split2_model.pt"),
                ("CRISP (Official, Self-Ctrl Debiased)", "crisp_debiased", CRISP_REPO / "model_weights" / "nips_split2_model.pt"),
                ("Naive Additive", "naive", None),
            ],
        ),
        # 2. STRICT UNSEEN-CT + CROSS-PLATFORM (split: Monocytes -> Myeloid cells unseen!)
        (
            "unseen_split",
            "split",
            [("CD14+ monocyte", "Myeloid cells"), ("CD16+ monocyte", "Myeloid cells")],
            [
                ("CellDrift (Strict)", "celldrift", ROOT / "results" / "runs" / "celldrift_neurips_split_s1327.pt"),
                ("CRISP (Official, Official Eval)", "crisp_raw", CRISP_REPO / "model_weights" / "nips_split_model.pt"),
                ("CRISP (Official, Self-Ctrl Debiased)", "crisp_debiased", CRISP_REPO / "model_weights" / "nips_split_model.pt"),
                ("Naive Additive", "naive", None),
            ],
        ),
        # 3. STRICT UNSEEN-CT + CROSS-PLATFORM (split3: NK & Cytotoxic T unseen!)
        (
            "unseen_split3",
            "split3",
            [("Natural killer cell", "NK cells"), ("Cytotoxic T cell", "T cells CD8+")],
            [
                ("CellDrift (Strict)", "celldrift", ROOT / "results" / "runs" / "celldrift_neurips_split3_s1327.pt"),
                ("Naive Additive", "naive", None),
            ],
        ),
        # 4. CRISP TUTORIAL PROTOCOL (split model -> seen NK / B / CD4+ T / CD8+ T cross-platform!)
        (
            "crisp_tutorial_seen_ct",
            "split",
            [
                ("Natural killer cell", "NK cells"),
                ("B cell", "B cells"),
                ("CD4+ T cell", "T cells CD4+"),
                ("Cytotoxic T cell", "T cells CD8+"),
            ],
            [
                ("CellDrift (Strict)", "celldrift", ROOT / "results" / "runs" / "celldrift_neurips_split_s1327.pt"),
                ("CRISP (Official, Official Eval)", "crisp_raw", CRISP_REPO / "model_weights" / "nips_split_model.pt"),
                ("CRISP (Official, Self-Ctrl Debiased)", "crisp_debiased", CRISP_REPO / "model_weights" / "nips_split_model.pt"),
                ("Naive Additive", "naive", None),
            ],
        ),
    ]

    # Cache loaded models & naive deltas
    cd_cache = {}
    crisp_cache = {}
    naive_cache = {}

    all_records = []
    # Also track per-platform manifold stats from CellDrift
    manifold_rows = []

    dmso_rdkit = drug_to_rdkit.get("DMSO")

    for proto_name, split_key, ct_pairs, model_specs in eval_specs:
        print(f"\n=== Running PBMC-Bench Protocol: {proto_name} ({split_key}) ===", flush=True)
        # Filter drugs to those present in NeurIPS OOD or train for this split & cell type
        if split_key not in naive_cache:
            naive_cache[split_key] = build_naive_additive_deltas(nips, cfg, split_key)
        naive_deltas = naive_cache[split_key]

        # Pre-load checkpoints for this protocol
        for m_name, m_kind, ckpt_p in model_specs:
            if m_kind == "celldrift" and str(ckpt_p) not in cd_cache:
                m, _ = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
                cd_cache[str(ckpt_p)] = m.to(device).eval()
            elif m_kind.startswith("crisp") and str(ckpt_p) not in crisp_cache:
                crisp_cache[str(ckpt_p)] = load_crisp_autoencoder(ckpt_p, device)

        # Precompute CRISP DMSO predictions per (ckpt, meth, pb_ct) for self-control debiasing
        crisp_dmso_cache = {}
        for m_name, m_kind, ckpt_p in model_specs:
            if m_kind == "crisp_debiased":
                ae = crisp_cache[str(ckpt_p)]
                for (meth, pb_ct), pool in pb_pools.items():
                    if any(pb_ct == p for p, _ in ct_pairs):
                        k = (str(ckpt_p), meth, pb_ct)
                        if k not in crisp_dmso_cache:
                            crisp_dmso_cache[k] = crisp_predict_mean(
                                ae, pool["fm"], dmso_rdkit, 1.0, device
                            )[nips_over_idx]

        # Collect drugs per (pb_ct, nips_ct) — only drugs with valid training/OOD reference
        for pb_ct, nips_ct in ct_pairs:
            drugs_for_ct = sorted(
                d for (ct_k, d) in nips_ref.keys()
                if ct_k == nips_ct and d in naive_deltas
            )
            avail_methods = sorted(meth for (meth, pct) in pb_pools.keys() if pct == pb_ct)
            print(f"  {pb_ct} -> {nips_ct}: {len(avail_methods)} platforms × {len(drugs_for_ct)} drugs", flush=True)

            # Evaluate each model across all (platform, drug) pairs
            # Note: cache CRISP raw predictions per (ckpt, meth, pb_ct, drug) so raw & debiased share 1 forward pass!
            crisp_pred_cache = {}
            for meth in avail_methods:
                pool = pb_pools[(meth, pb_ct)]
                mu_bench = pool["mu_bench"]
                fm_b = pool["fm"]

                for m_name, m_kind, ckpt_p in model_specs:
                    t_m = time.time()
                    alphas_m, dcos_m = [], []
                    for drug in drugs_for_ct:
                        ref = nips_ref[(nips_ct, drug)]
                        yt_d = ref["yt_delta"]
                        dose = ref["dose"]

                        if m_kind == "celldrift":
                            model = cd_cache[str(ckpt_p)]
                            dl_full, al_m, dc_m = celldrift_predict_delta(model, fm_b, d2i[drug], dose, device)
                            dl_over = dl_full[nips_over_idx]
                            # Anchored exact-mean shift on PBMC-Bench control: ReLU(mu_bench + delta) - mu_bench
                            yp_d = np.maximum(mu_bench + dl_over, 0.0) - mu_bench
                            alphas_m.append(al_m)
                            dcos_m.append(dc_m)
                        elif m_kind == "crisp_raw":
                            ck = (str(ckpt_p), meth, pb_ct, drug)
                            if ck not in crisp_pred_cache:
                                ae = crisp_cache[str(ckpt_p)]
                                crisp_pred_cache[ck] = crisp_predict_mean(
                                    ae, fm_b, drug_to_rdkit[drug], dose, device
                                )[nips_over_idx]
                            yp_d = crisp_pred_cache[ck] - mu_bench
                        elif m_kind == "crisp_debiased":
                            ck = (str(ckpt_p), meth, pb_ct, drug)
                            if ck not in crisp_pred_cache:
                                ae = crisp_cache[str(ckpt_p)]
                                crisp_pred_cache[ck] = crisp_predict_mean(
                                    ae, fm_b, drug_to_rdkit[drug], dose, device
                                )[nips_over_idx]
                            yp_d = crisp_pred_cache[ck] - crisp_dmso_cache[(str(ckpt_p), meth, pb_ct)]
                        elif m_kind == "naive":
                            dl_over = naive_deltas[drug][nips_over_idx]
                            yp_d = np.maximum(mu_bench + dl_over, 0.0) - mu_bench
                        else:
                            raise ValueError(m_kind)

                        met = compute_delta_metrics(yt_d, yp_d, ref["idx_de"], ref["idx_up25"])
                        all_records.append({
                            "protocol": proto_name,
                            "split": split_key,
                            "method": m_name,
                            "platform": meth,
                            "pb_cell_type": pb_ct,
                            "nips_cell_type": nips_ct,
                            "drug": drug,
                            **met,
                        })
                    if m_kind == "celldrift" and alphas_m:
                        manifold_rows.append({
                            "protocol": proto_name,
                            "split": split_key,
                            "platform": meth,
                            "pb_cell_type": pb_ct,
                            "nips_cell_type": nips_ct,
                            "n_cells": pool["n_cells"],
                            "d_cos_mean": float(np.mean(dcos_m)),
                            "alpha_mean": float(np.mean(alphas_m)),
                        })

    df = pd.DataFrame(all_records)
    df_man = pd.DataFrame(manifold_rows)

    # Aggregate summaries
    agg_cols = ["sign_acc_de", "pr_delta_de", "sp_delta_de", "mse_delta_de", "up25_sign", "up25_pr_d", "up25_sp_d", "up25_mse"]
    df_proto = df.groupby(["protocol", "method"], as_index=False)[agg_cols].mean()
    df_plat = df.groupby(["protocol", "platform", "method"], as_index=False)[agg_cols].mean()
    df_ct = df.groupby(["protocol", "pb_cell_type", "nips_cell_type", "method"], as_index=False)[agg_cols].mean()

    df_proto.to_csv(OUT_DIR / "pbmc_bench_summary.csv", index=False)
    df_plat.to_csv(OUT_DIR / "pbmc_bench_by_platform.csv", index=False)
    df_ct.to_csv(OUT_DIR / "pbmc_bench_by_celltype.csv", index=False)
    df_man.to_csv(OUT_DIR / "pbmc_bench_manifold_gating.csv", index=False)

    # Render clean Markdown report
    md = [
        "# PBMC-Bench Cross-Platform Zero-Shot Transfer Benchmark (9 Sequencing Technologies)",
        "",
        "- **Zero retraining**: Saved NeurIPS-trained models applied directly to external `pbmc_bench_pp_all.h5ad` (31,021 cells across 9 sequencing technologies: `10x Chromium (v3)`, `10x Chromium (v2)`, `v2 A/B`, `Drop-seq`, `inDrops`, `Seq-Well`, `CEL-Seq2`, `Smart-seq2`).",
        f"- **Aligned overlapping gene panel**: `{len(over_names)}` genes (`X_scGPT_blood`, cosine similarity `0.9632` to NeurIPS `X_scGPT`).",
        "- **Fair dual CRISP evaluation**: Includes both the exact CRISP tutorial formula (`yp_drug - ctrl_bench`) and a self-control debiased variant (`yp_drug - yp_dmso`) that cancels cross-platform baseline offsets.",
        "",
    ]
    for proto_name, title in [
        ("unseen_split2", "1. Strict Unseen-Cell-Type + Cross-Platform (`neurips:split2`: B cell & CD4+ T cell × 9 Platforms)"),
        ("unseen_split", "2. Strict Distant-Lineage + Cross-Platform (`neurips:split`: CD14+/CD16+ Monocytes -> Myeloid × 9 Platforms)"),
        ("unseen_split3", "3. Strict Unseen-Cell-Type + Cross-Platform (`neurips:split3`: NK & Cytotoxic T × 9 Platforms)"),
        ("crisp_tutorial_seen_ct", "4. Exact CRISP Tutorial Protocol (`neurips:split` model -> Seen PBMC Lineages × 9 Platforms)"),
    ]:
        sub = df_proto[df_proto["protocol"] == proto_name]
        if sub.empty:
            continue
        md.append(f"## {title}")
        md.append("")
        md.append("| Method | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 Sign ↑ | Up25 PrΔ ↑ | Up25 MSE ↓ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            md.append(
                f"| {r['method']} | {r['sign_acc_de']:.4f} | {r['pr_delta_de']:+.4f} | {r['sp_delta_de']:+.4f} | "
                f"{r['mse_delta_de']:.4f} | {r['up25_sign']:.4f} | {r['up25_pr_d']:+.4f} | {r['up25_mse']:.4f} |"
            )
        md.append("")

    # Per-platform table for unseen_split2
    sub_p = df_plat[df_plat["protocol"] == "unseen_split2"]
    if not sub_p.empty:
        md.append("## 5. Per-Platform Breakdown (`unseen_split2`: B cell & CD4+ T cell)")
        md.append("")
        md.append("| Platform | CellDrift SignAcc / PrΔ / Sp | CRISP Strict (Raw) SignAcc / PrΔ | CRISP Strict (Debiased) SignAcc / PrΔ | CRISP Official (Debiased) SignAcc / PrΔ | Naive Add SignAcc / PrΔ | CellDrift `d_cos` / `α(e0)` |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        man_p = df_man[df_man["protocol"] == "unseen_split2"].groupby("platform", as_index=False)[["d_cos_mean", "alpha_mean"]].mean().set_index("platform")
        for plat in sorted(sub_p["platform"].unique()):
            pp = sub_p[sub_p["platform"] == plat].set_index("method")
            def _fmt(m, with_sp=False):
                if m not in pp.index:
                    return "—"
                r = pp.loc[m]
                if with_sp:
                    return f"**{r['sign_acc_de']:.3f} / {r['pr_delta_de']:+.3f} / {r['sp_delta_de']:+.3f}**"
                return f"{r['sign_acc_de']:.3f} / {r['pr_delta_de']:+.3f}"
            ms = f"{man_p.loc[plat, 'd_cos_mean']:.4f} / {man_p.loc[plat, 'alpha_mean']:.3f}" if plat in man_p.index else "—"
            md.append(
                f"| {plat} | {_fmt('CellDrift (Strict)', True)} | {_fmt('CRISP (Strict, Official Eval)')} | "
                f"{_fmt('CRISP (Strict, Self-Ctrl Debiased)')} | {_fmt('CRISP (Official, Self-Ctrl Debiased)')} | "
                f"{_fmt('Naive Additive')} | {ms} |"
            )
        md.append("")

    (OUT_DIR / "pbmc_bench_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[PBMC-Bench] DONE in {time.time() - t_all:.1f}s -> {OUT_DIR / 'pbmc_bench_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
