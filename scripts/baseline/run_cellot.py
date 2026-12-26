#!/usr/bin/env python3
"""CellOT (ICNN Kantorovich Dual OT) baseline runner under the unified CellDrift protocol.

Imports `load_cellot_model`, `compute_loss_f`, `compute_loss_g` directly from
`/home/lihx/concert/baseline/cellot/cellot/models/cellot.py`.

Strict zero-shot design (Bunne et al., Nature Methods 2023):
  1. Fits an orthonormal PCA latent space (`latent_dim=50`, matching official
     `cellot/configs/models/cellot.yaml`) strictly on seen training cells (zero OOD leakage).
  2. Trains one ICNN Kantorovich dual pair `(f, g)` per perturbation key (`condition` on
     NeurIPS; `drug_dose_name` on SciPlex3) mapping cell-type-matched training control cells
     to training treated cells in latent space. Because 50-dim `[64,64,64,64]` ICNNs are
     latency-bound on GPU, trains perturbation maps in parallel across CPU workers
     (`torch.set_num_threads(1)` per worker, ~20-60x faster than serial GPU training!).
  3. At OOD/IID inference, projects control cells into the train-only PCA space, applies
     the learned Monge transport map `T_k(z) = grad g_k(z)`, and decodes on GPU back to full
     gene expression space.

Example:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 /home/lihx/anaconda3/envs/concert/bin/python \
        scripts/baseline/run_cellot.py --dataset neurips --split split2 --seed 1327
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from ml_collections import ConfigDict
from sklearn.utils.extmath import randomized_svd

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]
for p in (str(CELLDRIFT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.data import DATASET_PRESETS  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import (  # noqa: E402
    add_common_baseline_args,
    dense_slice,
    evaluate_baseline_unified,
    get_strict_train_indices,
    output_json_path,
    resolve_data_paths,
    resolve_repo_dir,
    save_baseline_outputs,
)


def parse_args():
    ap = argparse.ArgumentParser(description="Run CellOT (ICNN) baseline under unified CellDrift evaluation.")
    add_common_baseline_args(ap, default_method_subdir="cellot")
    ap.add_argument("--latent-dim", type=int, default=50, help="Train-only PCA latent dim (cellot.yaml default: 50).")
    ap.add_argument("--pca-max-cells", type=int, default=40000, help="Max strict-train cells used to fit PCA.")
    ap.add_argument("--n-iters", type=int, default=500, help="Outer ICNN optimization steps per perturbation.")
    ap.add_argument("--n-inner-iters", type=int, default=5, help="Inner g-updates per outer step.")
    ap.add_argument("--batch-size", type=int, default=128, help="Mini-batch size per perturbation.")
    ap.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate for O(1)-scaled ICNN.")
    ap.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Parallel CPU worker processes for training per-perturbation ICNNs (1 = serial).",
    )
    ap.add_argument(
        "--residual-recon",
        action="store_true",
        help="Use residual PCA decoding ReLU(x0 + (z_hat - z0) @ U^T) instead of standard ReLU(z_hat @ U^T + mu).",
    )
    ap.add_argument("--pred-batch-size", type=int, default=512)
    return ap.parse_args()


def build_cellot_config(lr: float) -> ConfigDict:
    cfg = ConfigDict()
    cfg.model = ConfigDict(
        {
            "name": "cellot",
            "hidden_units": [64, 64, 64, 64],
            "softplus_W_kernels": False,
            "g": {"fnorm_penalty": 1.0},
            "kernel_init_fxn": {"b": 0.1, "name": "uniform"},
        }
    )
    cfg.optim = ConfigDict(
        {
            "optimizer": "Adam",
            "lr": lr,
            "beta1": 0.5,
            "beta2": 0.9,
            "weight_decay": 0.0,
        }
    )
    return cfg


def fit_strict_pca(
    X_csr,
    train_idx: np.ndarray,
    n_components: int,
    max_cells: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit orthonormal PCA strictly on seen training cells."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sub_idx = train_idx
    if len(sub_idx) > max_cells:
        sub_idx = rng.choice(sub_idx, size=max_cells, replace=False)
    X_sub = dense_slice(X_csr, sub_idx)
    x_max = float(X_sub.max())
    mu = X_sub.mean(axis=0).astype(np.float32)
    X_centered = X_sub - mu[None, :]
    _, _, Vt = randomized_svd(X_centered, n_components=n_components, n_iter=4, random_state=seed)
    loadings = Vt.astype(np.float32)  # [K, G]
    print(
        f"[CellOT] Fitted strict train-only PCA (K={n_components}, fit_cells={len(sub_idx):,}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return mu, loadings, x_max


def project_in_chunks(X_csr, indices: np.ndarray, mu: np.ndarray, loadings_T: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Project sparse rows into PCA space in memory-bounded chunks."""
    out = np.empty((len(indices), loadings_T.shape[1]), dtype=np.float32)
    for st in range(0, len(indices), chunk):
        ed = min(st + chunk, len(indices))
        xb = dense_slice(X_csr, indices[st:ed])
        out[st:ed] = (xb - mu[None, :]) @ loadings_T
    return out


def _train_worker_task(payload: Tuple) -> Tuple[str, Dict[str, np.ndarray]]:
    """Top-level worker function for training a single CellOT ICNN map on 1 CPU thread."""
    akey, z_src_np, z_tgt_np, cellot_repo_str, lr, n_iters, n_inner_iters, batch_size, map_seed = payload
    if cellot_repo_str not in sys.path:
        sys.path.insert(0, cellot_repo_str)
    torch.set_num_threads(1)
    torch.manual_seed(map_seed)

    from cellot.models.cellot import (
        compute_loss_f,
        compute_loss_g,
        load_cellot_model,
    )

    config = build_cellot_config(lr=lr)
    z_src = torch.from_numpy(z_src_np)
    z_tgt = torch.from_numpy(z_tgt_np)
    input_dim = int(z_src.shape[1])

    (f, g), opts = load_cellot_model(config, input_dim=input_dim)
    n_src = z_src.shape[0]
    n_tgt = z_tgt.shape[0]
    bs = min(batch_size, max(16, min(n_src, n_tgt)))

    f.train()
    g.train()
    for _ in range(n_iters):
        t_idx = torch.randint(0, n_tgt, (bs,))
        target = z_tgt[t_idx]
        for _ in range(n_inner_iters):
            s_idx = torch.randint(0, n_src, (bs,))
            source = z_src[s_idx].detach().requires_grad_(True)
            opts.g.zero_grad(set_to_none=True)
            loss_g = compute_loss_g(f, g, source).mean()
            if (not g.softplus_W_kernels) and g.fnorm_penalty > 0:
                loss_g = loss_g + g.penalize_w()
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opts.g.step()

        s_idx = torch.randint(0, n_src, (bs,))
        source = z_src[s_idx].detach().requires_grad_(True)
        opts.f.zero_grad(set_to_none=True)
        loss_f = compute_loss_f(f, g, source, target).mean()
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
        opts.f.step()
        f.clamp_w()

    g.eval()
    return akey, {k: v.detach().cpu().numpy() for k, v in g.state_dict().items()}


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    strict_ood = not args.allow_ood_ctrl_leak
    out_json = output_json_path(args.out_dir, "cellot", args.dataset, args.split, args.seed, strict_ood=strict_ood)
    if out_json.exists() and not args.overwrite:
        print(f"[SKIP] {out_json} already exists (use --overwrite to re-run).", flush=True)
        return

    cellot_repo = resolve_repo_dir("cellot", args.repo_dir)
    if str(cellot_repo) not in sys.path:
        sys.path.insert(0, str(cellot_repo))
    from cellot.models.cellot import load_cellot_model  # noqa: E402

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    h5ad_path, _ = resolve_data_paths(args.dataset, data_dir=args.data_dir, h5ad=args.h5ad)
    print(f"[CellOT] Loading {h5ad_path} (repo={cellot_repo})...", flush=True)
    adata = sc.read_h5ad(h5ad_path)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)

    train_idx, _, n_leaked = get_strict_train_indices(adata, cfg, args.split, strict_ood=strict_ood)
    pca_mean, pca_loadings, x_max = fit_strict_pca(
        X_csr, train_idx, n_components=args.latent_dim, max_cells=args.pca_max_cells, seed=args.seed
    )
    loadings_T = pca_loadings.T  # [G, K]

    Z_train_raw = project_in_chunks(X_csr, train_idx, pca_mean, loadings_T)
    # Isotropic RMS scaling brings ICNN inputs to O(1) while preserving exact Euclidean W2 geometry
    z_scale = float(max(np.sqrt(np.mean(Z_train_raw ** 2)), 1e-3))
    Z_train = (Z_train_raw / z_scale).astype(np.float32)
    del Z_train_raw
    print(f"[CellOT] Applied isotropic train-only RMS scaling z_scale={z_scale:.4f}", flush=True)
    obs_tr = adata.obs.iloc[train_idx]
    ctrl_mask_tr = (obs_tr[cfg.control_key].values == 1)
    ct_tr = obs_tr[cfg.celltype_key].astype(str).values
    akey_tr = obs_tr[cfg.additive_key].astype(str).values

    ctrl_by_ct: Dict[str, np.ndarray] = {}
    for ct in sorted(set(ct_tr[ctrl_mask_tr].tolist())):
        pos = np.flatnonzero(ctrl_mask_tr & (ct_tr == ct))
        if len(pos) >= 5:
            ctrl_by_ct[ct] = Z_train[pos]
    all_ctrl_z = Z_train[ctrl_mask_tr]

    sp_vals_all = adata.obs[args.split].astype(str).values
    ctrl_vals_all = adata.obs[cfg.control_key].values == 1
    akey_all = adata.obs[cfg.additive_key].astype(str).values
    split_label_map = {"iid": "test", "ood": "ood"}
    eval_labels = [split_label_map[s] for s in args.eval_splits]
    needed_mask = np.isin(sp_vals_all, eval_labels) & (~ctrl_vals_all)
    needed_keys = set(np.unique(akey_all[needed_mask]).tolist())

    trt_pos_all = np.flatnonzero(~ctrl_mask_tr)
    trt_by_key: Dict[str, List[int]] = {}
    for p in trt_pos_all:
        k = akey_tr[p]
        if k in needed_keys:
            trt_by_key.setdefault(k, []).append(int(p))

    sorted_keys = sorted(trt_by_key.keys())
    rng = np.random.default_rng(args.seed)
    tasks = []
    for idx_k, akey in enumerate(sorted_keys):
        pos = np.asarray(trt_by_key[akey], dtype=np.int64)
        if len(pos) < 5:
            continue
        z_tgt_np = np.ascontiguousarray(Z_train[pos], dtype=np.float32)
        cts_k = ct_tr[pos]

        src_parts = []
        for ct_name, cnt in zip(*np.unique(cts_k, return_counts=True)):
            pool = ctrl_by_ct.get(str(ct_name))
            if pool is None or len(pool) == 0:
                continue
            n_draw = max(int(cnt), min(len(pool), 256))
            pick = rng.choice(len(pool), size=n_draw, replace=(len(pool) < n_draw))
            src_parts.append(pool[pick])
        z_src_np = np.ascontiguousarray(np.concatenate(src_parts, axis=0) if src_parts else all_ctrl_z, dtype=np.float32)
        tasks.append(
            (akey, z_src_np, z_tgt_np, str(cellot_repo), args.lr, args.n_iters, args.n_inner_iters, args.batch_size, args.seed + idx_k)
        )

    n_workers = max(1, min(args.num_workers, len(tasks)))
    print(
        f"[CellOT] Training {len(tasks)}/{len(needed_keys)} per-perturbation ICNN maps "
        f"(K={args.latent_dim}, iters={args.n_iters}, inner={args.n_inner_iters}, workers={n_workers})...",
        flush=True,
    )

    g_states: Dict[str, Dict[str, torch.Tensor]] = {}
    t_tr = time.time()
    done = 0

    if n_workers == 1:
        for payload in tasks:
            akey, st_np = _train_worker_task(payload)
            g_states[akey] = {k: torch.from_numpy(v) for k, v in st_np.items()}
            done += 1
            if done == 1 or done % 25 == 0 or done == len(tasks):
                elapsed = time.time() - t_tr
                eta = (len(tasks) - done) * elapsed / max(done, 1)
                print(f"  [CellOT] {done:4d}/{len(tasks)} maps trained ({elapsed:.1f}s elapsed, ETA {eta:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
            futs = [pool.submit(_train_worker_task, payload) for payload in tasks]
            for fut in as_completed(futs):
                akey, st_np = fut.result()
                g_states[akey] = {k: torch.from_numpy(v) for k, v in st_np.items()}
                done += 1
                if done == 1 or done % 25 == 0 or done == len(tasks):
                    elapsed = time.time() - t_tr
                    eta = (len(tasks) - done) * elapsed / max(done, 1)
                    print(f"  [CellOT] {done:4d}/{len(tasks)} maps trained ({elapsed:.1f}s elapsed, ETA {eta:.1f}s)", flush=True)

    train_elapsed = round(time.time() - t_tr, 1)
    if args.save_ckpt:
        ckpt_path = out_json.with_suffix(".pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "g_states": g_states,
                "pca_mean": pca_mean,
                "pca_loadings": pca_loadings,
                "z_scale": z_scale,
                "latent_dim": args.latent_dim,
            },
            str(ckpt_path),
        )
        print(f"[CellOT] Saved checkpoint to {ckpt_path}", flush=True)

    config = build_cellot_config(lr=args.lr)
    (_, g_eval), _ = load_cellot_model(config, input_dim=args.latent_dim)
    g_eval = g_eval.to(device).eval()
    pca_mean_t = torch.from_numpy(pca_mean).to(device)
    pca_loadings_t = torch.from_numpy(pca_loadings).to(device)
    add_key_name = cfg.additive_key

    def predict_fn(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        akey = f"{drug}_{dose}" if add_key_name == "drug_dose_name" else str(drug)
        state = g_states.get(akey)
        if state is None:
            return X_c.astype(np.float32)
        g_eval.load_state_dict(state)
        g_eval.eval()
        z0 = ((X_c - pca_mean[None, :]) @ loadings_T) / z_scale
        outs = []
        pbs = args.pred_batch_size
        with torch.enable_grad():
            for st in range(0, len(z0), pbs):
                ed = min(st + pbs, len(z0))
                zb = torch.from_numpy(z0[st:ed]).to(device).requires_grad_(True)
                zt = g_eval.transport(zb).detach() * z_scale
                with torch.no_grad():
                    if args.residual_recon:
                        xb = torch.from_numpy(X_c[st:ed]).to(device)
                        pred_b = (xb + (zt - zb.detach() * z_scale) @ pca_loadings_t).clamp(0.0, x_max)
                    else:
                        pred_b = (zt @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(0.0, x_max)
                    outs.append(pred_b.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    summary, per_group_dfs = evaluate_baseline_unified(
        adata,
        cfg,
        args.split,
        predict_fn,
        method_name="CellOT",
        seed=args.seed,
        strict_ood=strict_ood,
        device=str(device),
        eval_splits=args.eval_splits,
        run_clean_deg=(not args.skip_clean_deg),
        extra_meta={
            "train_elapsed_sec": train_elapsed,
            "latent_dim": args.latent_dim,
            "n_iters": args.n_iters,
            "n_inner_iters": args.n_inner_iters,
            "n_maps_trained": len(g_states),
            "residual_recon": bool(args.residual_recon),
            "n_leaked_removed": n_leaked if strict_ood else 0,
            "repo_dir": str(cellot_repo),
        },
    )
    save_baseline_outputs(summary, per_group_dfs, out_json, save_per_group=args.save_per_group)


if __name__ == "__main__":
    main()
