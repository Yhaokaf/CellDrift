"""Shared data and reporting for baseline training, with no shared optimizer or decoder."""

import argparse
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import scanpy as sc

from protocol import ROOT, RESULTS, contract, repo_info

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/baseline"))
from common import resolve_data_paths, resolve_repo_dir, get_strict_train_indices
from celldrift.data import DATASET_PRESETS
from celldrift.utils import set_seed
from audit_metrics import evaluate_fairness_unified, save_audit_result


# Keep the new integrations local to the audit, without changing the legacy runners.
AUDIT_REPOS = {
    "prnet": Path("/home1/lihx/bacdiff/baseline/PRnet"),
    "cellot": Path("/home1/lihx/bacdiff/baseline/cellot"),
    "scgen": Path("/home1/lihx/bacdiff/baseline/scgen"),
}


def parser(name):
    p = argparse.ArgumentParser(description=f"{name} with the shared CellDrift split")
    p.add_argument("--dataset", choices=sorted(DATASET_PRESETS), required=True)
    p.add_argument("--split", default="split")
    p.add_argument("--seed", type=int, default=1327)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=RESULTS / name)
    if name != "cellflow":
        p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def prepare(name, args):
    for key in ("epochs", "batch_size", "pred_batch_size", "steps", "iterations"):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            raise ValueError(f"{key} must be positive")
    repo = resolve_repo_dir(name, override=AUDIT_REPOS.get(name))
    sys.path.insert(0, str(repo))
    cfg = DATASET_PRESETS[args.dataset]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    set_seed(args.seed)
    path, parquet = resolve_data_paths(args.dataset)
    adata = sc.read_h5ad(path)
    if sp.issparse(adata.X) and not sp.isspmatrix_csr(adata.X):
        adata.X = adata.X.tocsr()
    rows, meta = contract(adata, cfg, args.dataset, args.split, args.seed)
    check, _, _ = get_strict_train_indices(adata, cfg, args.split, strict_ood=True)
    np.testing.assert_array_equal(rows, check)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.dataset}_{args.split}_s{args.seed}"
    return SimpleNamespace(
        args=args,
        repo=repo,
        device=device,
        cfg=cfg,
        adata=adata,
        train=rows,
        split_info=meta,
        parquet=parquet,
        suffix=suffix,
        name=name,
    )


def finish(ctx, pred, label, stem, **metadata):
    args = ctx.args
    out = args.out_dir / f"{stem}_{ctx.suffix}.json"
    if out.exists() and not args.overwrite:
        raise FileExistsError(out)
    summary, pg = evaluate_fairness_unified(
        ctx.adata,
        ctx.cfg,
        args.split,
        pred,
        method_name=label,
        seed=args.seed,
        strict_ood=True,
        device=str(ctx.device),
        eval_splits=("ood",),
        run_clean_deg=True,
        extra_meta=dict(family=ctx.name, upstream=repo_info(ctx.repo), **metadata),
    )
    from protocol import verify

    verify(ctx.split_info, summary["split_info"])
    save_audit_result(summary, out, per_group=pg)
    print(f"Saved {out}")


def output(ctx, stem):
    path = ctx.args.out_dir / f"{stem}_{ctx.suffix}.json"
    if path.exists() and not ctx.args.overwrite:
        raise FileExistsError(path)
    return path


def seen_conditions(ctx):
    """Methods without a chemical encoder can only fit observed interventions."""
    from collections import defaultdict
    from protocol import condition

    obs, cfg = ctx.adata.obs, ctx.cfg
    ctrl = obs[cfg.control_key].to_numpy() == 1
    drugs = obs[cfg.perturbation_key].astype(str).to_numpy()
    doses = obs[cfg.dose_key].to_numpy()
    groups = defaultdict(list)
    for i in ctx.train[~ctrl[ctx.train]]:
        groups[condition(drugs[i], doses[i])].append(i)
    ood = np.flatnonzero((obs[ctx.args.split].astype(str).to_numpy() == "ood") & ~ctrl)
    required = {condition(drugs[i], doses[i]) for i in ood}
    missing = required - groups.keys()
    if missing:
        raise SystemExit(
            f"N/A: {ctx.name} cannot predict {len(missing)} unseen drug/dose pairs. No partial score."
        )
    return ctx.train[ctrl[ctx.train]], groups, sorted(required)


def paired_rows(ctx):
    """Pair each eligible cell once to a training control in its pc_cov group."""
    obs, cfg = ctx.adata.obs, ctx.cfg
    groups = obs[cfg.pc_cov].astype(str).to_numpy()[ctx.train]
    is_ctrl = obs[cfg.control_key].to_numpy()[ctx.train] == 1
    rng = np.random.default_rng(ctx.args.seed)
    paired = np.empty_like(ctx.train)
    for label in np.unique(groups):
        mask = groups == label
        pool = ctx.train[mask & is_ctrl]
        if not len(pool):
            raise ValueError(f"No training controls for {label}")
        paired[mask] = rng.choice(pool, mask.sum())
    return paired
