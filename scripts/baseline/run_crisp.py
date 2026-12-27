#!/usr/bin/env python3
"""CRISP (PertAE) baseline runner under the unified CellDrift strict zero-shot evaluation protocol.

Imports official `CRISP.trainer.Trainer` / `CRISP.model.PertAE` directly from the
CRISP repository. By default enforces STRICT zero-shot evaluation (100% of OOD
cell-type control cells removed from `train`), matching CellDrift. Pass
`--allow-ood-ctrl-leak` to reproduce official leaked CRISP v1.

Example:
    CUDA_VISIBLE_DEVICES=0 /home/lihx/anaconda3/envs/concert/bin/python \
        scripts/baseline/run_crisp.py --dataset neurips --split split --seed 1327
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]
for p in (str(CELLDRIFT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.data import DATASET_PRESETS, canonicalize_smiles  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import (  # noqa: E402
    add_common_baseline_args,
    build_paired_fm_lookup,
    evaluate_baseline_unified,
    get_strict_train_indices,
    output_json_path,
    resolve_data_paths,
    resolve_repo_dir,
    save_baseline_outputs,
)


def parse_args():
    ap = argparse.ArgumentParser(description="Run CRISP (PertAE) baseline under unified CellDrift evaluation.")
    add_common_baseline_args(ap, default_method_subdir="crisp")
    ap.add_argument("--epochs", type=int, default=51, help="Official CRISP training epochs (default: 51).")
    ap.add_argument("--mmd-co", type=float, default=0.1, help="CRISP MMD loss weight.")
    ap.add_argument("--celltype-co", type=float, default=1.0, help="CRISP cell-type contrastive/cls weight.")
    ap.add_argument("--pred-batch-size", type=int, default=512)
    return ap.parse_args()


def build_aligned_rdkit_embedding(
    canon_smiles_sorted,
    drug_parquet_path: str,
    device: str,
) -> torch.nn.Embedding:
    """Load frozen RDKit embedding aligned exactly to CRISP's sorted canonical SMILES."""
    canon_smiles = [str(s) for s in canon_smiles_sorted]
    emb_df = pd.read_parquet(drug_parquet_path)
    idx_set = set(emb_df.index)
    missing = [s for s in canon_smiles if s not in idx_set]
    if missing:
        parq_canon = {canonicalize_smiles(str(k)): k for k in emb_df.index}
        resolved = [s if s in idx_set else parq_canon.get(s, s) for s in canon_smiles]
    else:
        resolved = canon_smiles
    weight = torch.tensor(emb_df.loc[resolved].values, dtype=torch.float32, device=device)
    return torch.nn.Embedding.from_pretrained(weight, freeze=True)


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    strict_ood = not args.allow_ood_ctrl_leak
    out_json = output_json_path(args.out_dir, "crisp", args.dataset, args.split, args.seed, strict_ood=strict_ood)
    if out_json.exists() and not args.overwrite:
        print(f"[SKIP] {out_json} already exists (use --overwrite to re-run).", flush=True)
        return

    crisp_repo = resolve_repo_dir("crisp", args.repo_dir)
    if str(crisp_repo) not in sys.path:
        sys.path.insert(0, str(crisp_repo))
    from CRISP.data import drug_to_idx  # noqa: E402
    from CRISP.trainer import Trainer as CRISPTrainer  # noqa: E402

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = args.device if torch.cuda.is_available() else "cpu"
    h5ad_path, drug_emb_path = resolve_data_paths(
        args.dataset, data_dir=args.data_dir, h5ad=args.h5ad, drug_emb=args.drug_emb
    )

    t0 = time.time()
    print(f"[CRISP] Loading {h5ad_path} (repo={crisp_repo})...", flush=True)
    adata_full = sc.read_h5ad(h5ad_path)

    sp_vals = adata_full.obs[args.split].astype(str).values
    cts = adata_full.obs[cfg.celltype_key].astype(str).values
    train_idx, ood_cts, n_leaked = get_strict_train_indices(adata_full, cfg, args.split, strict_ood=strict_ood)

    if strict_ood:
        leaked_mask = (sp_vals == "train") & np.isin(cts, ood_cts)
        adata_train_obj = adata_full[~leaked_mask].copy()
    else:
        adata_train_obj = adata_full.copy()

    # CRISP/data.py calls `data.X.A` which was removed in scipy >= 1.14; densify cleanly here.
    if sp.issparse(adata_train_obj.X):
        adata_train_obj.X = adata_train_obj.X.toarray().astype(np.float32)

    exp = CRISPTrainer()
    exp.device = device
    exp.init_dataset(
        adata_obj=adata_train_obj,
        perturbation_key=cfg.perturbation_key,
        dose_key=cfg.dose_key,
        smiles_key=cfg.smiles_key,
        celltype_key=cfg.celltype_key,
        FM_key=cfg.fm_key,
        control_key=cfg.control_key,
        pc_cov=cfg.pc_cov,
        degs_key=cfg.degs_key,
        pert_category=cfg.pert_category,
        split_ood=True,
        split_key=args.split,
        seed=args.seed,
    )
    exp.drug_embeddings = build_aligned_rdkit_embedding(
        exp.datasets["training"].canon_smiles_unique_sorted,
        drug_emb_path,
        device=device,
    )
    exp.init_model(mmd_co=args.mmd_co, celltype_co=args.celltype_co, seed=args.seed)
    ds_tr = exp.datasets["training"]
    bs = int(exp.autoencoder.hparams["batch_size"])
    print(
        f"[CRISP] Initialized in {time.time() - t0:.1f}s | "
        f"train_cells={len(ds_tr):,} | batch_size={bs} | "
        f"num_celltypes={ds_tr.num_celltypes} | num_drugs={ds_tr.num_drugs}",
        flush=True,
    )

    t_tr = time.time()
    n_tr = len(ds_tr)

    # Cache training tensors directly in GPU VRAM when ample free memory exists (eliminates CPU/PCIe bottleneck)
    gpu_cached = False
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        need_bytes = (
            ds_tr.genes.element_size() * ds_tr.genes.numel()
            + ds_tr.degs.element_size() * ds_tr.degs.numel()
            + ds_tr.paired_cell_embeddings.element_size() * ds_tr.paired_cell_embeddings.numel()
        )
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if ds_tr.neg_idx is not None and free_bytes > need_bytes + 8 * (1024 ** 3):
            genes_all = ds_tr.genes.to(device)
            degs_all = ds_tr.degs.to(device)
            fm_all = ds_tr.paired_cell_embeddings.to(device)
            drugs_all = ds_tr.drugs_idx.to(device)
            dosages_all = ds_tr.dosages.to(device)
            ct_all = ds_tr.celltype_idx.to(device)
            neg_map = torch.as_tensor(ds_tr.neg_idx, dtype=torch.long, device=device)
            covs_all = [c.to(device) for c in ds_tr.covariates] if ds_tr.covariates is not None else None
            gpu_cached = True
            print(f"[CRISP] Cached training tensors on GPU ({need_bytes / (1024 ** 3):.2f} GB)", flush=True)

    for epoch in range(args.epochs):
        ep_loss = 0.0
        ep_mse = 0.0
        n_batches = 0
        perm = torch.randperm(n_tr, device=device if gpu_cached else "cpu")
        for st in range(0, n_tr - bs + 1, bs):
            idx = perm[st : st + bs]
            if gpu_cached:
                nidx = neg_map[idx]
                genes = genes_all[idx]
                paired_emb = fm_all[idx]
                drugs_idx = drugs_all[idx]
                dosages = dosages_all[idx]
                degs = degs_all[idx]
                ct_idx = ct_all[idx]

                neg_genes = genes_all[nidx]
                neg_paired_emb = fm_all[nidx]
                neg_drugs_idx = drugs_all[nidx]
                neg_dosages = dosages_all[nidx]
                neg_degs = degs_all[nidx]
                neg_ct_idx = ct_all[nidx]

                if covs_all is None:
                    covariates = None
                    neg_covariates = None
                else:
                    covariates = [c[idx] for c in covs_all]
                    neg_covariates = [c[nidx] for c in covs_all]
            else:
                genes = ds_tr.genes[idx].to(device, non_blocking=True)
                paired_emb = ds_tr.paired_cell_embeddings[idx].to(device, non_blocking=True)
                drugs_idx = ds_tr.drugs_idx[idx].to(device, non_blocking=True)
                dosages = ds_tr.dosages[idx].to(device, non_blocking=True)
                degs = ds_tr.degs[idx].to(device, non_blocking=True)
                ct_idx = ds_tr.celltype_idx[idx].to(device, non_blocking=True)

                neg_genes = ds_tr.neg_genes[idx].to(device, non_blocking=True)
                neg_paired_emb = ds_tr.neg_paired_cell_embeddings[idx].to(device, non_blocking=True)
                neg_drugs_idx = ds_tr.neg_drugs_idx[idx].to(device, non_blocking=True)
                neg_dosages = ds_tr.neg_dosages[idx].to(device, non_blocking=True)
                neg_degs = ds_tr.neg_degs[idx].to(device, non_blocking=True)
                neg_ct_idx = ds_tr.neg_celltype_idx[idx].to(device, non_blocking=True)

                if ds_tr.covariates is None:
                    covariates = None
                    neg_covariates = None
                else:
                    covariates = [c[idx].to(device, non_blocking=True) for c in ds_tr.covariates]
                    neg_covariates = [c[idx].to(device, non_blocking=True) for c in ds_tr.neg_covariates]

            stats = exp.autoencoder.iter_update(
                genes=genes,
                cell_embeddings=paired_emb,
                drugs_idx=drugs_idx,
                dosages=dosages,
                degs=degs,
                celltype_idx=ct_idx,
                covariates=covariates,
                neg_genes=neg_genes,
                neg_cell_embeddings=neg_paired_emb,
                neg_drugs_idx=neg_drugs_idx,
                neg_dosages=neg_dosages,
                neg_degs=neg_degs,
                neg_celltype_idx=neg_ct_idx,
                neg_covariates=neg_covariates,
            )
            ep_loss += float(stats["loss"])
            ep_mse += float(stats["mse_loss"])
            n_batches += 1
        exp.autoencoder.scheduler_autoencoder.step()
        exp.autoencoder.scheduler_cell.step()
        if exp.autoencoder.num_drugs > 0:
            exp.autoencoder.scheduler_dosers.step()
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == args.epochs - 1:
            print(
                f"  [CRISP Epoch {epoch + 1:2d}/{args.epochs}] ({time.time() - t_tr:.1f}s) "
                f"loss={ep_loss / max(n_batches, 1):.4f} mse={ep_mse / max(n_batches, 1):.4f}",
                flush=True,
            )
    if gpu_cached:
        del genes_all, degs_all, fm_all, drugs_all, dosages_all, ct_all, neg_map, covs_all
        torch.cuda.empty_cache()
    train_elapsed = round(time.time() - t_tr, 1)

    if args.save_ckpt:
        ckpt_path = out_json.with_suffix(".pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            (exp.autoencoder.state_dict(), exp.autoencoder.init_args, exp.autoencoder.history),
            str(ckpt_path),
        )
        print(f"[CRISP] Saved checkpoint to {ckpt_path}", flush=True)

    _, _, d2i = drug_to_idx(np.array(adata_train_obj.obs[cfg.perturbation_key].astype(str).values))
    paired_fm_lookup = build_paired_fm_lookup(adata_full, cfg, args.split)
    ood_cts_set = set(ood_cts)
    exp.autoencoder.eval()

    @torch.no_grad()
    def predict_fn(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        primary_tag = "ood" if str(ct) in ood_cts_set else "iid"
        fm_in = None
        for tag in (primary_tag, "ood" if primary_tag == "iid" else "iid"):
            cand = paired_fm_lookup.get((tag, str(ct)))
            if cand is not None and len(cand) == len(X_c):
                fm_in = cand
                break
        if fm_in is None:
            fm_in = FM_c
        d_id = d2i[str(drug)]
        outs = []
        bs = args.pred_batch_size
        for st in range(0, len(X_c), bs):
            ed = min(st + bs, len(X_c))
            n = ed - st
            preds, _, _, _ = exp.autoencoder.predict(
                genes=torch.from_numpy(X_c[st:ed]).to(device),
                cell_embeddings=torch.from_numpy(fm_in[st:ed]).to(device),
                drugs_idx=torch.full((n,), d_id, dtype=torch.long, device=device),
                dosages=torch.full((n,), float(dose), dtype=torch.float32, device=device),
            )
            outs.append(preds.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    method_label = "CRISP (Strict)" if strict_ood else "CRISP (Official Leaked)"
    summary, per_group_dfs = evaluate_baseline_unified(
        adata_full,
        cfg,
        args.split,
        predict_fn,
        method_name=method_label,
        seed=args.seed,
        strict_ood=strict_ood,
        device=device,
        eval_splits=args.eval_splits,
        run_clean_deg=(not args.skip_clean_deg),
        extra_meta={
            "train_elapsed_sec": train_elapsed,
            "epochs": args.epochs,
            "mmd_co": args.mmd_co,
            "celltype_co": args.celltype_co,
            "n_leaked_removed": n_leaked if strict_ood else 0,
            "repo_dir": str(crisp_repo),
        },
    )
    save_baseline_outputs(summary, per_group_dfs, out_json, save_per_group=args.save_per_group)


if __name__ == "__main__":
    main()
