"""Official unmodified scGen (theislab/scgen) on the strict zero-leakage CellDrift benchmark.

- Imports clean upstream `/home1/lihx/bacdiff/baseline/scgen` with ZERO modifications to model
  architecture, loss, or official default hyperparameters:
    SCGEN(adata, n_hidden=800, n_latent=100, n_layers=2, dropout_rate=0.2, kl_weight=5e-5)
    model.train(max_epochs=100, batch_size=32, early_stopping=True, early_stopping_patience=25)
- Uses only a thin runtime key alias (`qzm`/`qzv` -> `qz_m`/`qz_v`) for scvi-tools 1.3.3
  compatibility (zero upstream repo edits, zero mathematical changes).
- Executes exact `SCGEN.predict()` balanced latent arithmetic (`balancer` + equal subsampling
  + mean latent shift `delta = mean(z_stim) - mean(z_ctrl)`) using pre-encoded `Z_train` to
  avoid redundant full-dataset AnnData copying/re-encoding across hundreds of conditions.
- Strictly zero-leakage: fits ONLY on `ctx.train` (`contract()`-verified) and rejects any
  split with unseen drug/dose conditions (`seen_conditions(ctx)` -> N/A, no partial scores).
"""

from __future__ import annotations

import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import anndata
import numpy as np
import torch

from native import finish, output, parser, prepare, seen_conditions
from protocol import condition


def _cond_str(drug, dose) -> str:
    d, v = condition(drug, dose)
    return f"{d}||{v}"


def _install_scvi13_compat(model) -> None:
    """Alias qz_m/qz_v -> qzm/qzv so unmodified scgen works with scvi-tools 1.3.x."""
    orig_inference = model.module.inference

    def _compat_inference(*args, **kwargs):
        out = orig_inference(*args, **kwargs)
        if "qzm" not in out and "qz_m" in out:
            out["qzm"] = out["qz_m"]
        if "qzv" not in out and "qz_v" in out:
            out["qzv"] = out["qz_v"]
        return out

    model.module.inference = _compat_inference


def _balance_indices(indices: np.ndarray, cell_types: np.ndarray) -> np.ndarray:
    """Exact index-space equivalent of `scgen._utils.balancer(adata, cell_type_key)`."""
    cts = cell_types[indices]
    class_names = np.unique(cts)
    by_cls = {cls: indices[cts == cls] for cls in class_names}
    max_number = max(len(v) for v in by_cls.values())
    parts = [idx[np.random.choice(len(idx), max_number)] for idx in by_cls.values()]
    return np.concatenate(parts)


def main():
    torch.set_num_threads(2)
    p = parser("scgen")
    # Official defaults from theislab/scgen tutorials & tests/test_scgen.py
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--early-stopping-patience", type=int, default=25)
    p.add_argument("--pred-batch-size", type=int, default=4096)
    args = p.parse_args()

    ctx = prepare("scgen", args)
    stem = "scgen_v2"
    out = output(ctx, stem)

    # Reject unseen-drug splits immediately (scGen has no chemical encoder)
    _, _, required = seen_conditions(ctx)

    import scgen
    import scvi

    scvi.settings.seed = args.seed
    scvi.settings.dl_num_workers = 0

    cfg = ctx.cfg
    obs_tr = ctx.adata.obs.iloc[ctx.train].copy()
    is_ctrl = obs_tr[cfg.control_key].to_numpy() == 1
    drugs = obs_tr[cfg.perturbation_key].astype(str).to_numpy()
    doses = obs_tr[cfg.dose_key].to_numpy(dtype=float)
    cond_col = np.where(
        is_ctrl,
        "__CTRL__",
        [_cond_str(d, v) for d, v in zip(drugs, doses)],
    )
    obs_tr["_scgen_cond"] = cond_col
    obs_tr[cfg.celltype_key] = obs_tr[cfg.celltype_key].astype(str)

    # Strict training-only AnnData view (keeps CSR sparse X without densifying full dataset)
    train_adata = anndata.AnnData(
        X=ctx.adata.X[ctx.train].copy(),
        obs=obs_tr[["_scgen_cond", cfg.celltype_key]].copy(),
        var=ctx.adata.var[[]].copy(),
    )

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    scgen.SCGEN.setup_anndata(
        train_adata,
        batch_key="_scgen_cond",
        labels_key=cfg.celltype_key,
    )
    # Exact upstream defaults: n_hidden=800, n_latent=100, n_layers=2, dropout_rate=0.2, kl_weight=5e-5
    model = scgen.SCGEN(train_adata)
    _install_scvi13_compat(model)

    if ctx.device.type == "cuda":
        accelerator = "gpu"
        devices = [ctx.device.index if ctx.device.index is not None else 0]
    else:
        accelerator = "cpu"
        devices = 1

    t0 = time.monotonic()
    model.train(
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        early_stopping=True,
        early_stopping_patience=args.early_stopping_patience,
        accelerator=accelerator,
        devices=devices,
        enable_progress_bar=False,
    )
    elapsed = time.monotonic() - t0
    epochs_done = len(model.history_.get("train_loss_epoch", []))

    model.module.to(ctx.device)
    model.module.eval()

    # Pre-encode strict training cells ONCE in eval mode (exact same deterministic qz_m as SCGEN.predict)
    Z_train = model.get_latent_representation(train_adata, batch_size=args.pred_batch_size)
    tr_conds = train_adata.obs["_scgen_cond"].to_numpy()
    tr_cts = train_adata.obs[cfg.celltype_key].to_numpy()
    ctrl_indices = np.flatnonzero(tr_conds == "__CTRL__")

    # Pre-index per-condition training rows and precompute exact SCGEN.predict() latent shift delta
    cond_to_indices = {}
    for idx, c in enumerate(tr_conds):
        if c != "__CTRL__":
            cond_to_indices.setdefault(c, []).append(idx)

    np.random.seed(args.seed)
    deltas = {}
    for d, v in required:
        key = _cond_str(d, v)
        stim_indices = np.asarray(cond_to_indices[key], dtype=np.int64)
        ctrl_bal = _balance_indices(ctrl_indices, tr_cts)
        stim_bal = _balance_indices(stim_indices, tr_cts)
        eq = min(len(ctrl_bal), len(stim_bal))
        cd_ind = np.random.choice(len(ctrl_bal), size=eq, replace=False)
        stim_ind = np.random.choice(len(stim_bal), size=eq, replace=False)
        latent_ctrl = Z_train[ctrl_bal[cd_ind]].mean(axis=0)
        latent_stim = Z_train[stim_bal[stim_ind]].mean(axis=0)
        deltas[(d, v)] = (latent_stim - latent_ctrl).astype(np.float32)

    if args.save_ckpt:
        torch.save(
            dict(
                state_dict=model.module.state_dict(),
                init_params=model.init_params_,
                deltas=deltas,
                epochs_completed=epochs_done,
                split_info=ctx.split_info,
            ),
            out.with_suffix(".pt"),
        )

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        delta = torch.as_tensor(deltas[condition(drug, dose)], dtype=torch.float32, device=ctx.device)
        out_chunks = []
        X_arr = np.asarray(X, dtype=np.float32)
        for i in range(0, len(X_arr), args.pred_batch_size):
            xb = torch.from_numpy(X_arr[i : i + args.pred_batch_size]).to(ctx.device)
            z_cd = model.module.inference(xb)["qz_m"]
            px = model.module.generative(z_cd + delta)["px"]
            out_chunks.append(px.cpu().numpy())
        return np.concatenate(out_chunks, axis=0)

    n_params = sum(p.numel() for p in model.module.parameters() if p.requires_grad)
    finish(
        ctx,
        predict,
        "scGen (official VAE)",
        stem,
        model_options=dict(
            n_hidden=800,
            n_latent=100,
            n_layers=2,
            dropout_rate=0.2,
            kl_weight=0.00005,
            use_batch_norm="both",
            use_layer_norm="none",
        ),
        training=dict(
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            early_stopping=True,
            early_stopping_patience=args.early_stopping_patience,
            epochs_completed=epochs_done,
            n_conditions=len(required),
        ),
        train_elapsed_sec=elapsed,
        n_params=n_params,
    )


if __name__ == "__main__":
    main()
