#!/usr/bin/env python3
"""Train and evaluate CellDrift on a single dataset split under strict zero-shot evaluation."""

import argparse
import os

import numpy as np
import torch

from celldrift import (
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
    safe_pearson,
)
from celldrift.utils import print_summary_table, save_json, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="Train and evaluate CellDrift (strict zero-shot).")
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True)
    ap.add_argument("--split", default="split", help="AnnData.obs split column (e.g. split, split2, split3).")
    ap.add_argument("--data-dir", default="data", help="Directory containing h5ad and drug_embeddings/ files.")
    ap.add_argument("--h5ad", default=None, help="Optional explicit path to .h5ad file.")
    ap.add_argument("--drug-emb", default=None, help="Optional explicit path to RDKit parquet file.")
    ap.add_argument("--out-dir", default="outputs", help="Output directory for JSON metrics and checkpoints.")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--pca-rank", type=int, default=128)
    ap.add_argument("--ood-tau", type=float, default=25.0)
    ap.add_argument("--stage1-steps", type=int, default=500)
    ap.add_argument("--stage2-steps", type=int, default=2500)
    ap.add_argument("--save-ckpt", action="store_true", help="Save self-describing .pt model checkpoint.")
    ap.add_argument("--save-per-group", action="store_true", help="Save per-group evaluation CSVs.")
    ap.add_argument("--eval-splits", nargs="+", default=["iid", "ood"], choices=["iid", "ood"])
    ap.add_argument("--run-clean-deg", action="store_true", help="Also run 5-protocol biological DEG audit.")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def resolve_paths(args, cfg):
    h5ad = args.h5ad or os.path.join(args.data_dir, cfg.default_h5ad)
    if not os.path.exists(h5ad):
        alt = os.path.join(args.data_dir, "downloaded", cfg.default_h5ad)
        if os.path.exists(alt):
            h5ad = alt
    drug_emb = args.drug_emb or os.path.join(args.data_dir, "drug_embeddings", cfg.default_drug_emb)
    if not os.path.exists(drug_emb):
        alt = os.path.join(args.data_dir, cfg.default_drug_emb)
        if os.path.exists(alt):
            drug_emb = alt
    return h5ad, drug_emb


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    h5ad_path, drug_emb_path = resolve_paths(args, cfg)
    adata, d2i, drug_emb = load_dataset_and_drugs(
        h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )

    evaluator = PerturbationEvaluator(adata, cfg=cfg, split_key=args.split, device=str(device))
    sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=args.split, strict_ood=True, seed=args.seed)
    centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=args.split, strict_ood=True)
    pca_basis = fit_train_pca(adata, cfg=cfg, split_key=args.split, rank=args.pca_rank, strict_ood=True, seed=args.seed)

    model = CellDriftModel(
        num_genes=adata.shape[1],
        num_drugs=len(d2i),
        drug_emb_matrix=drug_emb,
        train_centroids=centroids,
        pca_basis=pca_basis,
        ood_tau=args.ood_tau,
    ).to(device)

    train_cfg = TrainConfig(stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps)
    trainer = CellDriftTrainer(model, cfg=train_cfg, device=device)
    train_stats = trainer.fit(sampler, run_label="CellDrift [%s_%s | s%d]" % (args.dataset, args.split, args.seed))

    # Sanity diagnostic: compare shared_head magnitude against empirical Naive Additive
    sh_ps, sh_norms = [], []
    with torch.no_grad():
        for g in evaluator.eval_groups["ood"]["groups"]:
            tr_d = evaluator.train_drug_deltas.get(g["additive_key"])
            if tr_d is None:
                continue
            d_t = torch.tensor([d2i[g["drug"]]], dtype=torch.long, device=device)
            ds_t = torch.tensor([g["dose"]], dtype=torch.float32, device=device)
            d_sh = model.shared_head(model.encode_drug(d_t, ds_t))[0].cpu().numpy()
            idx_de = g["idx_de"]
            sh_ps.append(safe_pearson(d_sh[idx_de], tr_d[idx_de]))
            sh_norms.append(float(np.linalg.norm(d_sh[idx_de]) / (np.linalg.norm(tr_d[idx_de]) + 1e-8)))

    @torch.no_grad()
    def pred_fn(X_c, FM_c, drug, dose, ct):
        return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)

    summary, per_group_dfs = evaluator.evaluate(pred_fn, splits=tuple(args.eval_splits))
    summary.update(train_stats)
    summary["seed"] = args.seed
    summary["dataset"] = args.dataset
    summary["split"] = args.split
    summary["shared_vs_add_pearson"] = float(np.mean(sh_ps)) if sh_ps else 0.0
    summary["shared_vs_add_norm_med"] = float(np.median(sh_norms)) if sh_norms else 0.0

    print_summary_table("CellDrift [%s_%s | s%d]" % (args.dataset, args.split, args.seed), summary)

    if args.run_clean_deg:
        auditor = CleanDEGAuditor(evaluator)
        summary["clean_deg_audit"] = auditor.audit_model(model, d2i)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = "celldrift_%s_%s_s%d" % (args.dataset, args.split, args.seed)
    save_json(summary, os.path.join(args.out_dir, stem + ".json"))
    if args.save_per_group:
        for sp_name, df in per_group_dfs.items():
            df.to_csv(os.path.join(args.out_dir, f"{stem}_{sp_name}_per_group.csv"), index=False)
    if args.save_ckpt:
        model.save_checkpoint(
            os.path.join(args.out_dir, stem + ".pt"),
            extra={"dataset": args.dataset, "split": args.split, "seed": args.seed, "drug_to_idx": d2i},
        )
    print("Saved outputs to %s/%s.*" % (args.out_dir, stem), flush=True)


if __name__ == "__main__":
    main()
