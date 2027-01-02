#!/usr/bin/env python3
"""Train a locked confirmatory CellDrift v2 checkpoint (Section 11) strictly under outputs/section7_reliability/checkpoints/
without modifying results/baselines_native/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "scripts" / "baseline"
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import (  # noqa: E402
    CellDriftModel,
    CellDriftTrainer,
    DATASET_PRESETS,
    TrainConfig,
    build_drug_fingerprints,
    compute_manifold_centroids,
    fit_train_pca,
    get_train_drug_ids,
    load_dataset_and_drugs,
)
from celldrift.data import StrictZeroShotSampler  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import resolve_data_paths  # noqa: E402
from protocol import contract  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tahoe_rep")
    ap.add_argument("--split", default="split")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / "section7_reliability" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / f"celldrift_{args.dataset}_{args.split}_s{args.seed}.pt"
    if ckpt_out.exists():
        print(f"[cached locked ckpt] {ckpt_out}", flush=True)
        return

    cfg = DATASET_PRESETS[args.dataset]
    h5_p, emb_p = resolve_data_paths(args.dataset)
    adata, d2i, drug_emb = load_dataset_and_drugs(
        h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    drug_fp = build_drug_fingerprints(adata, d2i, cfg, radius=2, n_bits=1024, include_fcfp=True)
    _, split_info = contract(adata, cfg, args.dataset, args.split, args.seed)

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=args.split, strict_ood=True)
    pca_b = fit_train_pca(adata, cfg=cfg, split_key=args.split, rank=128, strict_ood=True, seed=args.seed)
    sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=args.split, strict_ood=True, seed=args.seed)
    train_drug_ids = get_train_drug_ids(sampler)
    is_large_multi = len(sampler.groups) > 6000
    s1 = 800 if is_large_multi else 500
    s2 = 3200 if is_large_multi else 2500
    ng = 16 if is_large_multi else 8
    model = CellDriftModel(
        num_genes=adata.shape[1],
        num_drugs=len(d2i),
        drug_emb_matrix=drug_emb,
        train_centroids=centroids,
        pca_basis=pca_b,
        ood_tau=25.0,
        train_drug_ids=train_drug_ids,
        drug_fp_matrix=drug_fp,
    ).to(device)
    trainer = CellDriftTrainer(model, cfg=TrainConfig(stage1_steps=s1, stage2_steps=s2, n_groups=ng), device=device)
    st = trainer.fit(sampler, run_label=f"Locked Confirmatory [{args.dataset}:{args.split}]")
    model.save_checkpoint(
        str(ckpt_out),
        extra={
            "split_info": split_info,
            "train_elapsed_sec": float(st["train_elapsed_sec"]),
            "drug_to_idx": d2i,
            "train_drug_ids": train_drug_ids,
            "locked_confirmatory": True,
        },
    )
    print(f"[saved locked ckpt] {ckpt_out} ({st['train_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
