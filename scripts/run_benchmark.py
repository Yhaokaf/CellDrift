#!/usr/bin/env python3
"""Multi-split x multi-seed benchmark runner for CellDrift."""

import argparse
import gc
import os

import numpy as np
import torch

from celldrift import (
    CellDriftModel,
    CellDriftTrainer,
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
    ap = argparse.ArgumentParser(description="Run multi-split x multi-seed CellDrift benchmark.")
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "neurips:split:1327", "neurips:split:42", "neurips:split:2025",
            "neurips:split2:1327", "neurips:split2:42", "neurips:split2:2025",
            "neurips:split3:1327", "neurips:split3:42", "neurips:split3:2025",
            "sciplex3:split:1327", "sciplex3:split:42", "sciplex3:split:2025",
            "sciplex3:split2:1327", "sciplex3:split2:42", "sciplex3:split2:2025",
            "sciplex3:split3:1327", "sciplex3:split3:42", "sciplex3:split3:2025",
        ],
        help="Task list formatted as dataset:split:seed",
    )
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="outputs/runs")
    ap.add_argument("--save-seed", type=int, default=1327, help="Save checkpoints for this seed only (-1 for none).")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def find_data_files(data_dir: str, cfg):
    h5ad = os.path.join(data_dir, cfg.default_h5ad)
    if not os.path.exists(h5ad):
        h5ad = os.path.join(data_dir, "downloaded", cfg.default_h5ad)
    drug_emb = os.path.join(data_dir, "drug_embeddings", cfg.default_drug_emb)
    if not os.path.exists(drug_emb):
        drug_emb = os.path.join(data_dir, cfg.default_drug_emb)
    return h5ad, drug_emb


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    grouped = {}
    for spec in args.tasks:
        ds, sp, sd = spec.split(":")
        grouped.setdefault(ds, []).append((sp, int(sd)))

    for ds, items in grouped.items():
        cfg = DATASET_PRESETS[ds]
        h5ad_path, drug_emb_path = find_data_files(args.data_dir, cfg)
        adata, d2i, drug_emb = load_dataset_and_drugs(
            h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
        )
        for sp, seed in items:
            out_json = os.path.join(args.out_dir, "celldrift_%s_%s_s%d.json" % (ds, sp, seed))
            if os.path.exists(out_json):
                print("[SKIP] %s already exists" % out_json, flush=True)
                continue

            set_seed(seed)
            evaluator = PerturbationEvaluator(adata, cfg=cfg, split_key=sp, device=str(device))
            sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=sp, strict_ood=True, seed=seed)
            centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=sp, strict_ood=True)
            pca_basis = fit_train_pca(adata, cfg=cfg, split_key=sp, rank=128, strict_ood=True, seed=seed)

            model = CellDriftModel(
                num_genes=adata.shape[1],
                num_drugs=len(d2i),
                drug_emb_matrix=drug_emb,
                train_centroids=centroids,
                pca_basis=pca_basis,
            ).to(device)

            trainer = CellDriftTrainer(model, cfg=TrainConfig(), device=device)
            stats = trainer.fit(sampler, run_label="CellDrift [%s_%s | s%d]" % (ds, sp, seed))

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

            summary, _ = evaluator.evaluate(pred_fn, splits=("iid", "ood"))
            summary.update(stats)
            summary["seed"] = seed
            summary["dataset"] = ds
            summary["split"] = sp
            summary["shared_vs_add_pearson"] = float(np.mean(sh_ps)) if sh_ps else 0.0
            summary["shared_vs_add_norm_med"] = float(np.median(sh_norms)) if sh_norms else 0.0
            print_summary_table("CellDrift [%s_%s | s%d]" % (ds, sp, seed), summary)

            save_json(summary, out_json)
            if seed == args.save_seed:
                model.save_checkpoint(
                    out_json.replace(".json", ".pt"),
                    extra={"dataset": ds, "split": sp, "seed": seed, "drug_to_idx": d2i},
                )

            del model, sampler, evaluator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del adata, drug_emb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
