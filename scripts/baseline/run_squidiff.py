#!/usr/bin/env python3
"""Squidiff (Nature Methods 2025) baseline runner under the unified CellDrift protocol.

Imports `create_model_and_diffusion`, `create_gaussian_diffusion`, and
`model_and_diffusion_defaults` directly from the official Squidiff repository
(`Squidiff/script_util.py`) with `use_encoder=True` and `use_drug_structure=True`,
conditioning on paired real control cells (`control_feature`) and standardized RDKit
descriptors + dose (`drug_dose`). Uses EMA weights and upstream `SpacedDiffusion`
DDIM sampling (`ddim25` / `ddim50`).

Representation modes:
  - `--repr pca` (default, `--pca-dim 128`): fits a strict train-only standardized PCA
    space (matching Squidiff's official low-dim diffusion regime, zero OOD leakage) so
    the 1000-step DDPM noise predictor converges cleanly in minutes across 18,211-gene
    NeurIPS and 5,000-gene SciPlex3 benchmarks, then decodes back to full gene space.
  - `--repr gene`: runs Squidiff directly in full gene space.

Example:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 /home/lihx/anaconda3/envs/concert/bin/python \
        scripts/baseline/run_squidiff.py --dataset neurips --split split2 --seed 1327
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import scipy.sparse as sp
import torch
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
    ap = argparse.ArgumentParser(description="Run Squidiff baseline under unified CellDrift evaluation.")
    add_common_baseline_args(ap, default_method_subdir="squidiff")
    ap.add_argument(
        "--repr",
        choices=["pca", "gene"],
        default="pca",
        help="Diffusion space: 'pca' (strict train-only standardized PCA, recommended) or 'gene' (raw full genes).",
    )
    ap.add_argument("--pca-dim", type=int, default=128, help="Strict train-only PCA dim when --repr=pca.")
    ap.add_argument("--pca-max-cells", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=60, help="Training epochs (default 60 for converged PCA diffusion).")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--diffusion-steps", type=int, default=1000)
    ap.add_argument("--ddim-steps", type=int, default=25, help="DDIM respacing steps at inference (e.g. 25 or 50).")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--pred-batch-size", type=int, default=512)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    strict_ood = not args.allow_ood_ctrl_leak
    out_json = output_json_path(args.out_dir, "squidiff", args.dataset, args.split, args.seed, strict_ood=strict_ood)
    if out_json.exists() and not args.overwrite:
        print(f"[SKIP] {out_json} already exists (use --overwrite to re-run).", flush=True)
        return

    squidiff_repo = resolve_repo_dir("squidiff", args.repo_dir)
    if str(squidiff_repo) not in sys.path:
        sys.path.insert(0, str(squidiff_repo))
    from Squidiff.script_util import (  # noqa: E402
        create_gaussian_diffusion,
        create_model_and_diffusion,
        model_and_diffusion_defaults,
    )

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    h5ad_path, drug_emb_path = resolve_data_paths(
        args.dataset, data_dir=args.data_dir, h5ad=args.h5ad, drug_emb=args.drug_emb
    )
    adata, d2i, drug_emb_raw = load_dataset_and_drugs(
        h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    drug_emb_std = standardize_drug_embeddings(drug_emb_raw).to(device)
    rdkit_dim = int(drug_emb_std.shape[1])

    train_idx, _, n_leaked = get_strict_train_indices(adata, cfg, args.split, strict_ood=strict_ood)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    num_genes = int(adata.shape[1])
    rng = np.random.default_rng(args.seed)

    pca_mean = None
    pca_loadings = None
    z_std = None
    X_train_rep = None

    if args.repr == "pca":
        t_pca = time.time()
        fit_idx = train_idx
        if len(fit_idx) > args.pca_max_cells:
            fit_idx = rng.choice(fit_idx, size=args.pca_max_cells, replace=False)
        X_fit = dense_slice(X_csr, fit_idx)
        x_max = float(X_fit.max())
        pca_mean = X_fit.mean(axis=0).astype(np.float32)
        n_pcs = min(args.pca_dim, num_genes, len(fit_idx))
        _, _, Vt = randomized_svd(X_fit - pca_mean[None, :], n_components=n_pcs, n_iter=4, random_state=args.seed)
        pca_loadings = Vt.astype(np.float32)  # [K, G]
        z_fit = (X_fit - pca_mean[None, :]) @ pca_loadings.T
        z_std = np.maximum(z_fit.std(axis=0), 1e-3).astype(np.float32)
        del X_fit, z_fit
        # Project all strict train cells into standardized PCA space (tiny: e.g. 80k x 128 ~ 40 MB)
        loadings_T = pca_loadings.T
        Z_tr = np.empty((len(train_idx), n_pcs), dtype=np.float32)
        for st in range(0, len(train_idx), 8192):
            ed = min(st + 8192, len(train_idx))
            xb = dense_slice(X_csr, train_idx[st:ed])
            Z_tr[st:ed] = ((xb - pca_mean[None, :]) @ loadings_T) / z_std[None, :]
        X_train_rep = torch.from_numpy(Z_tr).to(device)
        rep_lo = float(max(np.quantile(Z_tr, 0.0005), -12.0))
        rep_hi = float(min(np.quantile(Z_tr, 0.9995), 12.0))
        rep_dim = n_pcs
        print(
            f"[Squidiff] Fitted strict train-only PCA (K={n_pcs}, range=[{rep_lo:.2f}, {rep_hi:.2f}]) "
            f"in {time.time() - t_pca:.1f}s",
            flush=True,
        )
    else:
        est_bytes = int(len(train_idx)) * num_genes * 4
        if est_bytes <= 10 * (1024 ** 3):
            X_train_rep = dense_slice(X_csr, train_idx)
            x_max = float(X_train_rep.max())
            print(f"[Squidiff] Cached dense train matrix in RAM ({est_bytes / (1024 ** 3):.2f} GB)", flush=True)
        else:
            x_tr_sub = X_csr[train_idx]
            x_max = float(x_tr_sub.max()) if sp.issparse(x_tr_sub) else float(np.max(x_tr_sub))
        rep_lo, rep_hi = 0.0, x_max
        rep_dim = num_genes

    obs_tr = adata.obs.iloc[train_idx]
    ctrl_tr = (obs_tr[cfg.control_key].values == 1)
    pc_tr = obs_tr[cfg.pc_cov].astype(str).values
    drug_idx_tr = np.asarray([d2i[d] for d in obs_tr[cfg.perturbation_key].astype(str).values], dtype=np.int64)
    dose_raw_tr = obs_tr[cfg.dose_key].values.astype(np.float32)
    dose_tr = np.where(ctrl_tr, 0.0, normalize_dose_log1p(dose_raw_tr)).astype(np.float32)
    is_trt_tr = (~ctrl_tr).astype(np.float32)

    ctrl_locs_by_pc: Dict[str, np.ndarray] = {}
    all_ctrl_locs = np.flatnonzero(ctrl_tr)
    for pc in np.unique(pc_tr[ctrl_tr]):
        locs = np.flatnonzero(ctrl_tr & (pc_tr == pc))
        if len(locs) >= 1:
            ctrl_locs_by_pc[str(pc)] = locs

    drug_dim = rdkit_dim + 2
    model_cfg = model_and_diffusion_defaults()
    model_cfg.update(
        {
            "gene_size": rep_dim,
            "output_dim": rep_dim,
            "num_layers": args.num_layers,
            "class_cond": False,
            "use_encoder": True,
            "use_drug_structure": True,
            "drug_dimension": drug_dim,
            "comb_num": 1,
            "diffusion_steps": args.diffusion_steps,
            "noise_schedule": "linear",
            "timestep_respacing": "",
            "predict_xstart": False,
        }
    )
    model, train_diffusion = create_model_and_diffusion(**model_cfg)
    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    sample_diffusion = create_gaussian_diffusion(
        steps=args.diffusion_steps,
        noise_schedule="linear",
        timestep_respacing=f"ddim{args.ddim_steps}",
        predict_xstart=False,
        use_encoder=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)

    def make_drug_dose(d_ids: torch.Tensor, doses: torch.Tensor, is_trt: torch.Tensor) -> torch.Tensor:
        scale = (is_trt * (doses + 0.25)).unsqueeze(1)
        return torch.cat([drug_emb_std[d_ids] * scale, doses.unsqueeze(1), is_trt.unsqueeze(1)], dim=1)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Squidiff] Training MLPModel+Encoder (repo={squidiff_repo}) | repr={args.repr} | "
        f"dim={rep_dim} | params={n_params / 1e6:.2f}M | train_cells={len(train_idx):,} | "
        f"epochs={args.epochs} | ddim={args.ddim_steps}",
        flush=True,
    )

    n_train = len(train_idx)
    bs = args.batch_size
    D_tr_t = torch.from_numpy(drug_idx_tr).to(device)
    S_tr_t = torch.from_numpy(dose_tr).to(device)
    TRT_tr_t = torch.from_numpy(is_trt_tr).to(device)

    pc_groups = []
    for pc in np.unique(pc_tr):
        loc_idx = np.flatnonzero(pc_tr == pc)
        pool = ctrl_locs_by_pc.get(str(pc), all_ctrl_locs)
        pc_groups.append((loc_idx, pool))

    t_tr = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        paired_ctrl_locs = np.empty(n_train, dtype=np.int64)
        for loc_idx, pool in pc_groups:
            paired_ctrl_locs[loc_idx] = pool[rng.integers(0, len(pool), size=len(loc_idx))]

        perm = rng.permutation(n_train)
        ep_loss = 0.0
        n_steps = 0

        for start in range(0, n_train - bs + 1, bs):
            loc = perm[start : start + bs]
            c_loc = paired_ctrl_locs[loc]
            loc_t = torch.from_numpy(loc).to(device)
            if isinstance(X_train_rep, torch.Tensor):
                x_start = X_train_rep[loc_t]
                src = X_train_rep[torch.from_numpy(c_loc).to(device)]
            elif X_train_rep is not None:
                x_start = torch.from_numpy(X_train_rep[loc]).to(device, non_blocking=True)
                src = torch.from_numpy(X_train_rep[c_loc]).to(device, non_blocking=True)
            else:
                x_start = torch.from_numpy(dense_slice(X_csr, train_idx[loc])).to(device, non_blocking=True)
                src = torch.from_numpy(dense_slice(X_csr, train_idx[c_loc])).to(device, non_blocking=True)

            c_vec = make_drug_dose(D_tr_t[loc_t], S_tr_t[loc_t], TRT_tr_t[loc_t])
            t = torch.randint(0, train_diffusion.num_timesteps, (bs,), device=device)

            optimizer.zero_grad(set_to_none=True)
            terms = train_diffusion.training_losses(
                model,
                x_start,
                t,
                model_kwargs={"drug_dose": c_vec, "control_feature": src},
            )
            loss = terms["loss"].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)

            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"  [Squidiff Epoch {epoch:2d}/{args.epochs}] ({time.time() - t_tr:.1f}s) "
                f"loss={ep_loss / max(n_steps, 1):.5f}",
                flush=True,
            )

    train_elapsed = round(time.time() - t_tr, 1)
    if args.save_ckpt:
        ckpt_path = out_json.with_suffix(".pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ema_state_dict": ema_model.state_dict(), "model_cfg": model_cfg, "repr": args.repr, "drug_to_idx": d2i}
        if args.repr == "pca":
            payload.update({"pca_mean": pca_mean, "pca_loadings": pca_loadings, "z_std": z_std})
        torch.save(payload, str(ckpt_path))
        print(f"[Squidiff] Saved checkpoint to {ckpt_path}", flush=True)

    ema_model.eval()
    ctrl_drug = cfg.ctrl_drug_name
    pca_mean_t = torch.from_numpy(pca_mean).to(device) if pca_mean is not None else None
    pca_loadings_t = torch.from_numpy(pca_loadings).to(device) if pca_loadings is not None else None
    z_std_t = torch.from_numpy(z_std).to(device) if z_std is not None else None
    loadings_T_np = pca_loadings.T if pca_loadings is not None else None

    @torch.inference_mode()
    def predict_fn(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        d_id = d2i[str(drug)]
        is_trt = 0.0 if str(drug) == ctrl_drug else 1.0
        dose_val = 0.0 if is_trt == 0.0 else float(np.log1p(max(float(dose), 0.0)))
        outs = []
        pbs = args.pred_batch_size

        if args.repr == "pca":
            z0_all = ((X_c - pca_mean[None, :]) @ loadings_T_np) / z_std[None, :]
            for st in range(0, len(z0_all), pbs):
                ed = min(st + pbs, len(z0_all))
                n = ed - st
                src = torch.from_numpy(z0_all[st:ed]).to(device)
                d_t = torch.full((n,), d_id, dtype=torch.long, device=device)
                s_t = torch.full((n,), dose_val, dtype=torch.float32, device=device)
                trt_t = torch.full((n,), is_trt, dtype=torch.float32, device=device)
                c_vec = make_drug_dose(d_t, s_t, trt_t)
                z_sem = ema_model.encoder(None, label=None, drug_dose=c_vec, control_feature=src)
                z_samp = sample_diffusion.ddim_sample_loop(
                    ema_model,
                    shape=(n, rep_dim),
                    model_kwargs={"z_mod": z_sem},
                    denoised_fn=lambda x: x.clamp(rep_lo, rep_hi),
                    device=device,
                    eta=1.0,
                )
                x_rec = ((z_samp * z_std_t.unsqueeze(0)) @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(0.0, x_max)
                outs.append(x_rec.cpu().numpy())
            return np.concatenate(outs, axis=0).astype(np.float32)

        for st in range(0, len(X_c), pbs):
            ed = min(st + pbs, len(X_c))
            n = ed - st
            src = torch.from_numpy(X_c[st:ed]).to(device)
            d_t = torch.full((n,), d_id, dtype=torch.long, device=device)
            s_t = torch.full((n,), dose_val, dtype=torch.float32, device=device)
            trt_t = torch.full((n,), is_trt, dtype=torch.float32, device=device)
            c_vec = make_drug_dose(d_t, s_t, trt_t)
            z_sem = ema_model.encoder(None, label=None, drug_dose=c_vec, control_feature=src)
            samp = sample_diffusion.ddim_sample_loop(
                ema_model,
                shape=(n, num_genes),
                model_kwargs={"z_mod": z_sem},
                denoised_fn=lambda x: x.clamp(0.0, x_max),
                device=device,
                eta=1.0,
            )
            outs.append(samp.clamp(0.0, x_max).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    summary, per_group_dfs = evaluate_baseline_unified(
        adata,
        cfg,
        args.split,
        predict_fn,
        method_name=f"Squidiff ({args.repr}, DDIM-{args.ddim_steps})",
        seed=args.seed,
        strict_ood=strict_ood,
        device=str(device),
        eval_splits=args.eval_splits,
        run_clean_deg=(not args.skip_clean_deg),
        extra_meta={
            "train_elapsed_sec": train_elapsed,
            "repr": args.repr,
            "pca_dim": args.pca_dim if args.repr == "pca" else None,
            "epochs": args.epochs,
            "ddim_steps": args.ddim_steps,
            "n_params": n_params,
            "n_leaked_removed": n_leaked if strict_ood else 0,
            "repo_dir": str(squidiff_repo),
        },
    )
    save_baseline_outputs(summary, per_group_dfs, out_json, save_per_group=args.save_per_group)


if __name__ == "__main__":
    main()
