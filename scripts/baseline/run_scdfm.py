#!/usr/bin/env python3
"""scDFM (ICLR 2026) baseline runner under the unified CellDrift strict zero-shot protocol.

Imports the official scDFM Differential Perceiver model (`src.models.origin.model.model`)
and Conditional Optimal Transport Flow Matching path (`AffineProbPath` + `CondOTScheduler`)
directly from `/home/lihx/concert/baseline/scDFM`, together with scDFM's multi-sigma
unbiased MMD distributional loss (`mmd2_unbiased_multi_sigma`).

Strict zero-shot adaptation for full-transcriptome chemical perturbation benchmarks
(NeurIPS 18,211 genes / SciPlex3 5,000 HVGs):
  - Default `--repr pca` (`--pca-dim 128`): fits a strict train-only orthonormal PCA basis
    (zero OOD control leakage) and represents each cell as 128 standardized continuous tokens
    for full-sequence Differential Perceiver flow matching, reconstructing all G genes cleanly.
  - Optional `--repr gene` (`--gene-chunk 256`): runs scDFM directly on gene tokens (sampling
    gene chunks during training and chunk-integrating all G genes at inference).
  - Drug+dose conditioning: standardized RDKit molecular descriptors + drug ID + Softplus
    doser projected to `d_model` and passed via `OriginModel(..., perturbation_emb=...)`.
  - Distributional batching: each training step samples a single strict-training
    `(pc_cov, pert_category)` group of paired controls and treated cells (matching scDFM's
    `same_perturbation=True` requirement for distributional MMD).

Example:
    CUDA_VISIBLE_DEVICES=0 /home/lihx/anaconda3/envs/concert/bin/python \
        scripts/baseline/run_scdfm.py --dataset neurips --split split --seed 1327
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.extmath import randomized_svd

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]
for p in (str(CELLDRIFT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.data import DATASET_PRESETS, load_dataset_and_drugs  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import (  # noqa: E402
    add_common_baseline_args,
    dense_slice,
    evaluate_baseline_unified,
    get_strict_train_indices,
    normalize_dose_log1p,
    output_json_path,
    resolve_data_paths,
    resolve_repo_dir,
    save_baseline_outputs,
    standardize_drug_embeddings,
)


def parse_args():
    ap = argparse.ArgumentParser(description="Run scDFM (ICLR 2026) baseline under unified CellDrift evaluation.")
    add_common_baseline_args(ap, default_method_subdir="scdfm")
    ap.add_argument(
        "--repr",
        choices=["pca", "gene"],
        default="pca",
        help="Token representation: 'pca' (strict train-only PCA tokens, fast & global) or 'gene' (chunked gene tokens).",
    )
    ap.add_argument("--pca-dim", type=int, default=128, help="Number of train-only PCA tokens when --repr=pca.")
    ap.add_argument("--pca-max-cells", type=int, default=40000, help="Max strict-train cells for fitting PCA.")
    ap.add_argument("--gene-chunk", type=int, default=256, help="Tokens per step/chunk when --repr=gene.")
    ap.add_argument("--d-model", type=int, default=128, help="scDFM Transformer width (official run.sh default: 128).")
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--nlayers", type=int, default=4, help="Differential Perceiver blocks (official default: 4).")
    ap.add_argument("--steps", type=int, default=5000, help="Total training optimization steps.")
    ap.add_argument("--batch-size", type=int, default=48, help="Cells per distributional group step (official: 48).")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.5, help="Multi-sigma MMD loss weight (official run.sh default: 0.5).")
    ap.add_argument("--ode-steps", type=int, default=8, help="Midpoint ODE integration steps at inference.")
    ap.add_argument("--pred-batch-size", type=int, default=128)
    ap.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 autocast on CUDA.")
    return ap.parse_args()


def pairwise_sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x, y, p=2) ** 2


@torch.no_grad()
def median_sigmas(x: torch.Tensor, scales: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)) -> List[float]:
    d2 = pairwise_sq_dists(x, x)
    eye = torch.eye(d2.size(0), dtype=torch.bool, device=d2.device)
    tri = d2[~eye]
    if tri.numel() == 0:
        return [1.0]
    med = torch.median(tri).clamp_min(1e-6)
    s2 = torch.tensor(scales, device=x.device, dtype=x.dtype) * med
    return [float(s.item()) for s in torch.sqrt(s2)]


def mmd2_unbiased_multi_sigma(x: torch.Tensor, y: torch.Tensor, sigmas: List[float]) -> torch.Tensor:
    """Exact scDFM multi-sigma unbiased MMD^2 loss (from scDFM/src/script/run.py)."""
    m, n = x.size(0), y.size(0)
    if m < 2 or n < 2:
        return torch.tensor(0.0, device=x.device, dtype=x.dtype)
    dxx = pairwise_sq_dists(x, x)
    dyy = pairwise_sq_dists(y, y)
    dxy = pairwise_sq_dists(x, y)
    vals = []
    for sigma in sigmas:
        beta = 1.0 / (2.0 * (sigma ** 2) + 1e-12)
        kxx = torch.exp(-beta * dxx)
        kyy = torch.exp(-beta * dyy)
        kxy = torch.exp(-beta * dxy)
        term_xx = (kxx.sum() - kxx.diag().sum()) / (m * (m - 1) + 1e-12)
        term_yy = (kyy.sum() - kyy.diag().sum()) / (n * (n - 1) + 1e-12)
        term_xy = kxy.mean()
        vals.append(term_xx + term_yy - 2.0 * term_xy)
    return torch.stack(vals).mean()


class ChemicalDrugConditioner(nn.Module):
    """Chemical drug + dose encoder outputting (B, d_model) embeddings for scDFM OriginModel."""

    def __init__(self, drug_emb_std: torch.Tensor, d_model: int, dropout: float = 0.15):
        super().__init__()
        num_drugs, rdkit_dim = drug_emb_std.shape
        self.register_buffer("rdkit_table", drug_emb_std.float())
        self.drug_id_emb = nn.Embedding(num_drugs, d_model)
        nn.init.normal_(self.drug_id_emb.weight, std=0.02)
        self.rdkit_mlp = nn.Sequential(
            nn.Linear(rdkit_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.doser = nn.Sequential(
            nn.Linear(d_model + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Softplus(),
        )

    def forward(self, drug_idx: torch.Tensor, dose_log1p: torch.Tensor, is_ctrl: torch.Tensor) -> torch.Tensor:
        h_rdkit = self.rdkit_mlp(self.rdkit_table[drug_idx])
        h_id = self.drug_id_emb(drug_idx)
        if self.training:
            keep = (torch.rand(drug_idx.shape[0], 1, device=drug_idx.device) > 0.15).float()
            h_raw = h_rdkit + keep * h_id
        else:
            h_raw = h_rdkit + h_id
        scale = self.doser(torch.cat([h_raw, dose_log1p.unsqueeze(-1)], dim=-1))
        h = h_raw * scale
        return h * (1.0 - is_ctrl.float()).unsqueeze(-1)


class ScDFMChemicalWrapper(nn.Module):
    """Wraps unmodified upstream scDFM OriginModel with chemical drug+dose conditioning."""

    def __init__(self, backbone: nn.Module, drug_cond: ChemicalDrugConditioner):
        super().__init__()
        self.backbone = backbone
        self.drug_cond = drug_cond

    def forward(
        self,
        token_ids: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_ctrl: torch.Tensor,
        drug_idx: torch.Tensor,
        dose_log1p: torch.Tensor,
        is_ctrl: torch.Tensor,
    ) -> torch.Tensor:
        p_emb = self.drug_cond(drug_idx, dose_log1p, is_ctrl)
        return self.backbone(
            gene_id=token_ids,
            cell_1=x_t,
            t=t,
            cell_2=x_ctrl,
            perturbation_id=None,
            gene_id_all=token_ids,
            perturbation_emb=p_emb,
            mode="predict_y",
        )


def build_strict_group_indices(
    adata,
    cfg,
    split_key: str,
    d2i: Dict[str, int],
    strict_ood: bool,
) -> Tuple[Dict[str, np.ndarray], List[Dict], np.ndarray, int]:
    """Build strict zero-shot distributional training groups keyed by (pc_cov, pert_category)."""
    train_idx, _, n_leaked = get_strict_train_indices(adata, cfg, split_key, strict_ood=strict_ood)
    obs = adata.obs
    ctrl_vals = obs[cfg.control_key].values == 1
    pc_vals = obs[cfg.pc_cov].astype(str).values
    comb_vals = obs[cfg.pert_category].astype(str).values
    drug_vals = obs[cfg.perturbation_key].astype(str).values
    dose_vals = obs[cfg.dose_key].values.astype(np.float32)

    ctrl_pools: Dict[str, np.ndarray] = {}
    tr_ctrl_idx = train_idx[ctrl_vals[train_idx]]
    for pc in np.unique(pc_vals[tr_ctrl_idx]):
        rows = tr_ctrl_idx[pc_vals[tr_ctrl_idx] == pc]
        if len(rows) >= 5:
            ctrl_pools[str(pc)] = rows

    tr_trt_idx = train_idx[~ctrl_vals[train_idx]]
    df_tr = pd.DataFrame(
        {
            "pc": pc_vals[tr_trt_idx],
            "comb": comb_vals[tr_trt_idx],
            "pos": tr_trt_idx,
        }
    )

    groups: List[Dict] = []
    for (pc, _), sub in df_tr.groupby(["pc", "comb"], observed=True):
        if pc not in ctrl_pools or len(sub) < 5:
            continue
        pos = sub["pos"].values
        drug = str(drug_vals[pos[0]])
        if drug not in d2i:
            continue
        dose = float(normalize_dose_log1p(dose_vals[pos[0]]))
        groups.append(
            {
                "pc": str(pc),
                "rows": pos,
                "drug_idx": int(d2i[drug]),
                "dose_log1p": dose,
                "is_ctrl": 0,
            }
        )

    # Add identity control groups so unperturbed cells map cleanly to control distribution
    ctrl_drug_idx = int(d2i[cfg.ctrl_drug_name])
    for pc, rows in ctrl_pools.items():
        if len(rows) >= 10:
            groups.append(
                {
                    "pc": str(pc),
                    "rows": rows,
                    "drug_idx": ctrl_drug_idx,
                    "dose_log1p": 0.0,
                    "is_ctrl": 1,
                }
            )

    print(
        f"[scDFM] Built {len(groups)} distributional training groups across {len(ctrl_pools)} strict ctrl pools",
        flush=True,
    )
    return ctrl_pools, groups, train_idx, n_leaked


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    strict_ood = not args.allow_ood_ctrl_leak
    out_json = output_json_path(args.out_dir, "scdfm", args.dataset, args.split, args.seed, strict_ood=strict_ood)
    if out_json.exists() and not args.overwrite:
        print(f"[SKIP] {out_json} already exists (use --overwrite to re-run).", flush=True)
        return

    scdfm_repo = resolve_repo_dir("scdfm", args.repo_dir)
    if str(scdfm_repo) not in sys.path:
        sys.path.insert(0, str(scdfm_repo))
    from src.flow_matching.path import AffineProbPath  # noqa: E402
    from src.flow_matching.path.scheduler import CondOTScheduler  # noqa: E402
    from src.models.origin.model import model as ScDFMOriginModel  # noqa: E402

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16) and torch.cuda.is_bf16_supported()

    h5ad_path, drug_emb_path = resolve_data_paths(
        args.dataset, data_dir=args.data_dir, h5ad=args.h5ad, drug_emb=args.drug_emb
    )
    adata, d2i, drug_emb_raw = load_dataset_and_drugs(
        h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    drug_emb_std = standardize_drug_embeddings(drug_emb_raw)

    ctrl_pools, groups, train_idx, n_leaked = build_strict_group_indices(
        adata, cfg, args.split, d2i, strict_ood=strict_ood
    )
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    num_genes = int(adata.shape[1])

    x_tr_sub = X_csr[train_idx]
    x_max = float(x_tr_sub.max()) if sp.issparse(x_tr_sub) else float(np.max(x_tr_sub))

    rng = np.random.default_rng(args.seed)
    pca_mean = None
    pca_loadings = None
    z_std = None
    Z_all_tr: Dict[int, np.ndarray] = {}

    if args.repr == "pca":
        t_pca = time.time()
        fit_idx = train_idx
        if len(fit_idx) > args.pca_max_cells:
            fit_idx = rng.choice(fit_idx, size=args.pca_max_cells, replace=False)
        X_fit = dense_slice(X_csr, fit_idx)
        pca_mean = X_fit.mean(axis=0).astype(np.float32)
        _, _, Vt = randomized_svd(X_fit - pca_mean[None, :], n_components=args.pca_dim, n_iter=4, random_state=args.seed)
        pca_loadings = Vt.astype(np.float32)  # [K, G]
        z_fit = (X_fit - pca_mean[None, :]) @ pca_loadings.T
        z_std = np.maximum(z_fit.std(axis=0), 1e-3).astype(np.float32)
        del X_fit, z_fit
        print(
            f"[scDFM] Fitted strict train-only PCA tokens (K={args.pca_dim}) in {time.time() - t_pca:.1f}s",
            flush=True,
        )
        # Pre-project all strict train rows once for ultra-fast distributional batching (~100 MB)
        loadings_T = pca_loadings.T
        Z_train_mat = np.empty((len(train_idx), args.pca_dim), dtype=np.float32)
        for st in range(0, len(train_idx), 8192):
            ed = min(st + 8192, len(train_idx))
            xb = dense_slice(X_csr, train_idx[st:ed])
            Z_train_mat[st:ed] = ((xb - pca_mean[None, :]) @ loadings_T) / z_std[None, :]
        # Map global row id -> local index in Z_train_mat
        global_to_local = np.full(adata.shape[0], -1, dtype=np.int64)
        global_to_local[train_idx] = np.arange(len(train_idx), dtype=np.int64)
        ntoken = args.pca_dim
    else:
        Z_train_mat = None
        global_to_local = None
        ntoken = num_genes

    backbone = ScDFMOriginModel(
        ntoken=ntoken,
        d_model=args.d_model,
        nhead=args.nhead,
        d_hid=args.d_model * 4,
        nlayers=args.nlayers,
        dropout=0.1,
        fusion_method="differential_perceiver",
        perturbation_function="drug",
        use_perturbation_interaction=False,
    )
    drug_cond = ChemicalDrugConditioner(drug_emb_std=drug_emb_std, d_model=args.d_model)
    wrapper = ScDFMChemicalWrapper(backbone, drug_cond).to(device)
    flow_path = AffineProbPath(scheduler=CondOTScheduler())

    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=1e-5)

    n_params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    print(
        f"[scDFM] Training DiffPerceiver Flow Matching (repo={scdfm_repo}) | repr={args.repr} | "
        f"ntoken={ntoken} | d_model={args.d_model} | nlayers={args.nlayers} | "
        f"params={n_params / 1e6:.2f}M | steps={args.steps} | gamma_mmd={args.gamma} | bf16={use_bf16}",
        flush=True,
    )

    bs = args.batch_size
    fixed_pca_ids = (
        torch.arange(args.pca_dim, dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1)
        if args.repr == "pca"
        else None
    )

    t_tr = time.time()
    acc_fm = 0.0
    acc_mmd = 0.0
    acc_cnt = 0

    for step in range(1, args.steps + 1):
        wrapper.train()
        g = groups[int(rng.integers(0, len(groups)))]
        src_pool = ctrl_pools[g["pc"]]
        tgt_pool = g["rows"]

        s_rows = src_pool[rng.integers(0, len(src_pool), size=bs)]
        t_rows = tgt_pool[rng.integers(0, len(tgt_pool), size=bs)]

        if args.repr == "pca":
            source = torch.from_numpy(Z_train_mat[global_to_local[s_rows]]).to(device, non_blocking=True)
            target = torch.from_numpy(Z_train_mat[global_to_local[t_rows]]).to(device, non_blocking=True)
            tok_ids = fixed_pca_ids
        else:
            gene_sub = rng.choice(num_genes, size=min(args.gene_chunk, num_genes), replace=False)
            source = torch.from_numpy(dense_slice(X_csr, s_rows)[:, gene_sub]).to(device, non_blocking=True)
            target = torch.from_numpy(dense_slice(X_csr, t_rows)[:, gene_sub]).to(device, non_blocking=True)
            tok_ids = torch.from_numpy(gene_sub).long().to(device).unsqueeze(0).expand(bs, -1)

        d_idx = torch.full((bs,), g["drug_idx"], dtype=torch.long, device=device)
        dose_t = torch.full((bs,), g["dose_log1p"], dtype=torch.float32, device=device)
        is_c = torch.full((bs,), g["is_ctrl"], dtype=torch.long, device=device)

        t = torch.rand(bs, device=device)
        noise = torch.randn_like(target)
        path_sample = flow_path.sample(t=t, x_0=noise, x_1=target)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            v_pred = wrapper(tok_ids, path_sample.x_t, path_sample.t, source, d_idx, dose_t, is_c)
            loss_fm = ((v_pred - path_sample.dx_t) ** 2).mean()
            if args.gamma > 0.0:
                x1_hat = (path_sample.x_t + v_pred * (1.0 - t).unsqueeze(-1)).float()
                tgt_f = target.float()
                sigmas = median_sigmas(tgt_f)
                loss_mmd = mmd2_unbiased_multi_sigma(x1_hat, tgt_f, sigmas)
                loss = loss_fm + args.gamma * loss_mmd
            else:
                loss_mmd = torch.tensor(0.0, device=device)
                loss = loss_fm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        acc_fm += float(loss_fm.item())
        acc_mmd += float(loss_mmd.item())
        acc_cnt += 1

        if step == 1 or step % 500 == 0 or step == args.steps:
            print(
                f"  [scDFM Step {step:5d}/{args.steps}] ({time.time() - t_tr:.1f}s) "
                f"fm={acc_fm / max(acc_cnt, 1):.4f} mmd={acc_mmd / max(acc_cnt, 1):.4f}",
                flush=True,
            )
            acc_fm = 0.0
            acc_mmd = 0.0
            acc_cnt = 0

    train_elapsed = round(time.time() - t_tr, 1)
    if args.save_ckpt:
        ckpt_path = out_json.with_suffix(".pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": wrapper.state_dict(),
            "repr": args.repr,
            "d_model": args.d_model,
            "nlayers": args.nlayers,
            "drug_to_idx": d2i,
        }
        if args.repr == "pca":
            payload.update({"pca_mean": pca_mean, "pca_loadings": pca_loadings, "z_std": z_std})
        torch.save(payload, str(ckpt_path))
        print(f"[scDFM] Saved checkpoint to {ckpt_path}", flush=True)

    wrapper.eval()
    ctrl_drug = cfg.ctrl_drug_name
    dt = 1.0 / max(args.ode_steps, 1)

    @torch.inference_mode()
    def integrate_midpoint(
        tok_ids_1d: torch.Tensor,
        src_t: torch.Tensor,
        d_id: int,
        dose_log1p: float,
        is_c_val: int,
    ) -> torch.Tensor:
        n, seq_len = src_t.shape
        tok = tok_ids_1d.unsqueeze(0).expand(n, -1)
        d_t = torch.full((n,), d_id, dtype=torch.long, device=device)
        s_t = torch.full((n,), dose_log1p, dtype=torch.float32, device=device)
        ic_t = torch.full((n,), is_c_val, dtype=torch.long, device=device)
        p_emb = wrapper.drug_cond(d_t, s_t, ic_t)

        x = torch.randn((n, seq_len), device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for step_i in range(args.ode_steps):
                t1 = torch.full((n,), step_i * dt, device=device, dtype=torch.float32)
                v1 = wrapper.backbone(tok, x, t1, src_t, perturbation_emb=p_emb, mode="predict_y").float()
                x_mid = x + 0.5 * dt * v1
                tm = torch.full((n,), (step_i + 0.5) * dt, device=device, dtype=torch.float32)
                v2 = wrapper.backbone(tok, x_mid, tm, src_t, perturbation_emb=p_emb, mode="predict_y").float()
                x = x + dt * v2
        return x

    loadings_T_eval = pca_loadings.T if args.repr == "pca" else None
    pca_mean_t = torch.from_numpy(pca_mean).to(device) if pca_mean is not None else None
    pca_loadings_t = torch.from_numpy(pca_loadings).to(device) if pca_loadings is not None else None
    z_std_t = torch.from_numpy(z_std).to(device) if z_std is not None else None
    pca_tok_1d = torch.arange(args.pca_dim, dtype=torch.long, device=device) if args.repr == "pca" else None

    @torch.inference_mode()
    def predict_fn(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        d_id = d2i[str(drug)]
        is_c_val = 1 if str(drug) == ctrl_drug else 0
        dose_log1p = 0.0 if is_c_val == 1 else float(np.log1p(max(float(dose), 0.0)))
        pbs = args.pred_batch_size

        if args.repr == "pca":
            z0 = ((X_c - pca_mean[None, :]) @ loadings_T_eval) / z_std[None, :]
            outs = []
            for st in range(0, len(z0), pbs):
                ed = min(st + pbs, len(z0))
                src_t = torch.from_numpy(z0[st:ed]).to(device)
                z_hat = integrate_midpoint(pca_tok_1d, src_t, d_id, dose_log1p, is_c_val)
                x_rec = ((z_hat * z_std_t.unsqueeze(0)) @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(0.0, x_max)
                outs.append(x_rec.cpu().numpy())
            return np.concatenate(outs, axis=0).astype(np.float32)

        # Native gene-token chunked integration
        out = np.empty_like(X_c, dtype=np.float32)
        chunk = args.gene_chunk
        for g_st in range(0, num_genes, chunk):
            g_ed = min(g_st + chunk, num_genes)
            tok_1d = torch.arange(g_st, g_ed, dtype=torch.long, device=device)
            for st in range(0, len(X_c), pbs):
                ed = min(st + pbs, len(X_c))
                src_t = torch.from_numpy(X_c[st:ed, g_st:g_ed]).to(device)
                y_hat = integrate_midpoint(tok_1d, src_t, d_id, dose_log1p, is_c_val)
                out[st:ed, g_st:g_ed] = y_hat.clamp(0.0, x_max).cpu().numpy()
        return out

    summary, per_group_dfs = evaluate_baseline_unified(
        adata,
        cfg,
        args.split,
        predict_fn,
        method_name=f"scDFM ({args.repr})",
        seed=args.seed,
        strict_ood=strict_ood,
        device=str(device),
        eval_splits=args.eval_splits,
        run_clean_deg=(not args.skip_clean_deg),
        extra_meta={
            "train_elapsed_sec": train_elapsed,
            "repr": args.repr,
            "pca_dim": args.pca_dim if args.repr == "pca" else None,
            "d_model": args.d_model,
            "nlayers": args.nlayers,
            "steps": args.steps,
            "gamma_mmd": args.gamma,
            "ode_steps": args.ode_steps,
            "n_params": n_params,
            "n_leaked_removed": n_leaked if strict_ood else 0,
            "repo_dir": str(scdfm_repo),
        },
    )
    save_baseline_outputs(summary, per_group_dfs, out_json, save_per_group=args.save_per_group)


if __name__ == "__main__":
    main()
