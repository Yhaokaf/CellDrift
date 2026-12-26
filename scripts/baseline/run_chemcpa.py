#!/usr/bin/env python3
"""ChemCPA (ComPert) baseline runner under the unified CellDrift strict zero-shot protocol.

Imports `ComPert` directly from `/home/lihx/concert/baseline/chemCPA/chemCPA/model.py`,
uses frozen standardized RDKit molecular descriptors with `doser_type="amortized"`,
disables discrete cell-type covariates (`num_covariates=[0]`) so unseen OOD cell types
generalize zero-shot through `encoder(genes)`, and trains with alternating adversarial
disentanglement + Gaussian NLL reconstruction.

Example:
    CUDA_VISIBLE_DEVICES=0 /home/lihx/anaconda3/envs/concert/bin/python \
        scripts/baseline/run_chemcpa.py --dataset neurips --split split --seed 1327
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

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
    ap = argparse.ArgumentParser(description="Run ChemCPA (ComPert) baseline under unified CellDrift evaluation.")
    add_common_baseline_args(ap, default_method_subdir="chemcpa")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--latent-dim", type=int, default=128)
    ap.add_argument("--ae-width", type=int, default=512)
    ap.add_argument("--ae-depth", type=int, default=3)
    ap.add_argument("--adv-steps", type=int, default=2)
    ap.add_argument("--reg-adversary", type=float, default=2.0)
    ap.add_argument("--penalty-adversary", type=float, default=2.0)
    ap.add_argument("--ae-lr", type=float, default=1e-3)
    ap.add_argument("--adv-lr", type=float, default=3e-4)
    ap.add_argument(
        "--sample-gaussian",
        action="store_true",
        help="Sample N(mean, sqrt(var)) from ComPert Gaussian decoder instead of deterministic mean.",
    )
    ap.add_argument("--pred-batch-size", type=int, default=512)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    strict_ood = not args.allow_ood_ctrl_leak
    out_json = output_json_path(args.out_dir, "chemcpa", args.dataset, args.split, args.seed, strict_ood=strict_ood)
    if out_json.exists() and not args.overwrite:
        print(f"[SKIP] {out_json} already exists (use --overwrite to re-run).", flush=True)
        return

    chemcpa_repo = resolve_repo_dir("chemcpa", args.repo_dir)
    if str(chemcpa_repo) not in sys.path:
        sys.path.insert(0, str(chemcpa_repo))
    from chemCPA.model import ComPert  # noqa: E402

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    h5ad_path, drug_emb_path = resolve_data_paths(
        args.dataset, data_dir=args.data_dir, h5ad=args.h5ad, drug_emb=args.drug_emb
    )
    adata, d2i, drug_emb_raw = load_dataset_and_drugs(
        h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    drug_emb_std = standardize_drug_embeddings(drug_emb_raw)

    train_idx, _, n_leaked = get_strict_train_indices(adata, cfg, args.split, strict_ood=strict_ood)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)

    # Cache dense float32 training matrix in CPU RAM when <= 10 GB to avoid repeated CSR slicing
    est_bytes = int(len(train_idx)) * int(adata.shape[1]) * 4
    X_train_dense = dense_slice(X_csr, train_idx) if est_bytes <= 10 * (1024 ** 3) else None
    if X_train_dense is not None:
        x_max = float(X_train_dense.max())
        print(f"[ChemCPA] Cached dense train matrix in RAM ({est_bytes / (1024 ** 3):.2f} GB)", flush=True)
    else:
        x_tr_sub = X_csr[train_idx]
        x_max = float(x_tr_sub.max()) if sp.issparse(x_tr_sub) else float(np.max(x_tr_sub))

    drug_names_all = adata.obs[cfg.perturbation_key].astype(str).values
    drug_idx_tr = np.asarray([d2i[d] for d in drug_names_all[train_idx]], dtype=np.int64)
    ctrl_tr = (adata.obs[cfg.control_key].values[train_idx] == 1)
    dose_raw_tr = adata.obs[cfg.dose_key].values[train_idx].astype(np.float32)
    dose_tr = np.where(ctrl_tr, 0.0, normalize_dose_log1p(dose_raw_tr)).astype(np.float32)
    is_trt_tr = (~ctrl_tr).astype(np.float32)

    num_genes = int(adata.shape[1])
    num_drugs = len(d2i)
    hparams = {
        "dim": args.latent_dim,
        "dosers_width": 64,
        "dosers_depth": 2,
        "dosers_lr": args.ae_lr,
        "dosers_wd": 1e-6,
        "autoencoder_width": args.ae_width,
        "autoencoder_depth": args.ae_depth,
        "adversary_width": 128,
        "adversary_depth": 2,
        "reg_adversary": args.reg_adversary,
        "penalty_adversary": args.penalty_adversary,
        "autoencoder_lr": args.ae_lr,
        "adversary_lr": args.adv_lr,
        "autoencoder_wd": 1e-6,
        "adversary_wd": 1e-4,
        "adversary_steps": args.adv_steps,
        "batch_size": args.batch_size,
        "step_size_lr": 15,
        "embedding_encoder_width": 256,
        "embedding_encoder_depth": 1,
    }
    drug_embedding_layer = torch.nn.Embedding.from_pretrained(drug_emb_std.to(device), freeze=True)

    # num_covariates=[0]: unseen OOD cell types have no discrete covariate ID;
    # basal cell-type state flows strictly through encoder(genes).
    model = ComPert(
        num_genes=num_genes,
        num_drugs=num_drugs,
        num_covariates=[0],
        device=device,
        seed=0,
        doser_type="amortized",
        decoder_activation="ReLU",
        hparams=hparams,
        drug_embeddings=drug_embedding_layer,
        use_drugs_idx=True,
        enable_cpa_mode=False,
    ).to(device)

    ae_params = (
        list(model.encoder.parameters())
        + list(model.decoder.parameters())
        + list(model.drug_embedding_encoder.parameters())
    )
    doser_params = list(model.dosers.parameters())
    adv_params = list(model.adversary_drugs.parameters())

    opt_ae = torch.optim.Adam(
        [
            {"params": ae_params, "lr": hparams["autoencoder_lr"], "weight_decay": hparams["autoencoder_wd"]},
            {"params": doser_params, "lr": hparams["dosers_lr"], "weight_decay": hparams["dosers_wd"]},
        ]
    )
    opt_adv = torch.optim.Adam(adv_params, lr=hparams["adversary_lr"], weight_decay=hparams["adversary_wd"])
    sched_ae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, T_max=max(args.epochs, 1), eta_min=1e-5)
    sched_adv = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adv, T_max=max(args.epochs, 1), eta_min=1e-5)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[ChemCPA] Training ComPert (repo={chemcpa_repo}) | params={n_params / 1e6:.2f}M | "
        f"train_cells={len(train_idx):,} | genes={num_genes} | drugs={num_drugs} | epochs={args.epochs}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    t_tr = time.time()
    n_train = len(train_idx)
    bs = args.batch_size
    step_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        ep_recon = 0.0
        ep_adv = 0.0
        n_ae = 0
        n_adv = 0

        for start in range(0, n_train - bs + 1, bs):
            loc = perm[start : start + bs]
            if X_train_dense is not None:
                genes_b = torch.from_numpy(X_train_dense[loc]).to(device, non_blocking=True)
            else:
                genes_b = torch.from_numpy(dense_slice(X_csr, train_idx[loc])).to(device, non_blocking=True)
            d_b = torch.from_numpy(drug_idx_tr[loc]).to(device, non_blocking=True)
            s_b = torch.from_numpy(dose_tr[loc]).to(device, non_blocking=True)
            trt_b = torch.from_numpy(is_trt_tr[loc]).to(device, non_blocking=True)

            drug_targets = F.one_hot(d_b, num_classes=num_drugs).float() * trt_b.unsqueeze(1)
            step_counter += 1

            if step_counter % (args.adv_steps + 1) != 0:
                with torch.no_grad():
                    latent_basal = model.encoder(genes_b)
                latent_basal = latent_basal.detach().requires_grad_(True)
                pred_d = model.adversary_drugs(latent_basal)
                adv_loss = model.loss_adversary_drugs(pred_d, drug_targets)
                gp = torch.autograd.grad(pred_d.sum(), latent_basal, create_graph=True)[0].pow(2).mean()
                opt_adv.zero_grad(set_to_none=True)
                (adv_loss + args.penalty_adversary * gp).backward()
                torch.nn.utils.clip_grad_norm_(adv_params, 5.0)
                opt_adv.step()
                ep_adv += float(adv_loss.item())
                n_adv += 1
            else:
                rec, _, (latent_basal, _, _) = model.predict(
                    genes=genes_b,
                    drugs_idx=d_b,
                    dosages=s_b,
                    covariates=None,
                    return_latent_basal=True,
                )
                dim = rec.size(1) // 2
                means = rec[:, :dim]
                vars_ = rec[:, dim:].clamp(min=1e-4)
                recon_loss = model.loss_autoencoder(input=means, target=genes_b, var=vars_)

                for p in adv_params:
                    p.requires_grad_(False)
                adv_loss = model.loss_adversary_drugs(model.adversary_drugs(latent_basal), drug_targets)
                loss = recon_loss - args.reg_adversary * adv_loss
                opt_ae.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ae_params + doser_params, 5.0)
                opt_ae.step()
                for p in adv_params:
                    p.requires_grad_(True)
                ep_recon += float(recon_loss.item())
                n_ae += 1

        sched_ae.step()
        sched_adv.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"  [ChemCPA Epoch {epoch:2d}/{args.epochs}] ({time.time() - t_tr:.1f}s) "
                f"recon={ep_recon / max(n_ae, 1):.4f} adv={ep_adv / max(n_adv, 1):.4f}",
                flush=True,
            )

    train_elapsed = round(time.time() - t_tr, 1)
    if args.save_ckpt:
        ckpt_path = out_json.with_suffix(".pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "hparams": hparams, "drug_to_idx": d2i}, str(ckpt_path))
        print(f"[ChemCPA] Saved checkpoint to {ckpt_path}", flush=True)

    model.eval()
    ctrl_drug = cfg.ctrl_drug_name

    @torch.no_grad()
    def predict_fn(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        d_id = d2i[str(drug)]
        dose_val = 0.0 if str(drug) == ctrl_drug else float(np.log1p(max(float(dose), 0.0)))
        outs = []
        pbs = args.pred_batch_size
        for st in range(0, len(X_c), pbs):
            ed = min(st + pbs, len(X_c))
            n = ed - st
            src = torch.from_numpy(X_c[st:ed]).to(device)
            d_t = torch.full((n,), d_id, dtype=torch.long, device=device)
            s_t = torch.full((n,), dose_val, dtype=torch.float32, device=device)
            rec, _ = model.predict(genes=src, drugs_idx=d_t, dosages=s_t, covariates=None)
            dim = rec.size(1) // 2
            means = rec[:, :dim]
            if args.sample_gaussian:
                vars_ = rec[:, dim:].clamp(min=1e-4)
                pred = torch.normal(means, vars_.sqrt())
            else:
                pred = means
            outs.append(pred.clamp(min=0.0, max=x_max).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    summary, per_group_dfs = evaluate_baseline_unified(
        adata,
        cfg,
        args.split,
        predict_fn,
        method_name="ChemCPA",
        seed=args.seed,
        strict_ood=strict_ood,
        device=str(device),
        eval_splits=args.eval_splits,
        run_clean_deg=(not args.skip_clean_deg),
        extra_meta={
            "train_elapsed_sec": train_elapsed,
            "epochs": args.epochs,
            "n_params": n_params,
            "sample_gaussian": bool(args.sample_gaussian),
            "n_leaked_removed": n_leaked if strict_ood else 0,
            "repo_dir": str(chemcpa_repo),
        },
    )
    save_baseline_outputs(summary, per_group_dfs, out_json, save_per_group=args.save_per_group)


if __name__ == "__main__":
    main()
