#!/usr/bin/env python3
"""Run the 5-protocol artifact-free biological DEG audit on a saved CellDrift checkpoint + baselines."""

import argparse
import os

import torch

from celldrift import (
    CellDriftModel,
    CleanDEGAuditor,
    DATASET_PRESETS,
    PerturbationEvaluator,
    load_dataset_and_drugs,
)
from celldrift.utils import save_json


def parse_args():
    ap = argparse.ArgumentParser(description="5-protocol biological DEG audit for CellDrift.")
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True)
    ap.add_argument("--split", default="split")
    ap.add_argument("--ckpt", required=True, help="Path to saved CellDrift .pt checkpoint.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--h5ad", default=None)
    ap.add_argument("--drug-emb", default=None)
    ap.add_argument("--out", default="outputs/clean_deg_audit.json")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    h5ad = args.h5ad or os.path.join(args.data_dir, cfg.default_h5ad)
    if not os.path.exists(h5ad):
        h5ad = os.path.join(args.data_dir, "downloaded", cfg.default_h5ad)
    drug_emb_path = args.drug_emb or os.path.join(args.data_dir, "drug_embeddings", cfg.default_drug_emb)
    if not os.path.exists(drug_emb_path):
        drug_emb_path = os.path.join(args.data_dir, cfg.default_drug_emb)

    adata, d2i, _ = load_dataset_and_drugs(
        h5ad, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    evaluator = PerturbationEvaluator(adata, cfg=cfg, split_key=args.split, device=str(device))
    auditor = CleanDEGAuditor(evaluator)

    results = auditor.audit_baselines()

    model, _ = CellDriftModel.from_checkpoint(args.ckpt, map_location=str(device))
    model = model.to(device).eval()
    results["celldrift"] = auditor.audit_model(model, d2i, use_flow=True, steps=4)
    results["celldrift_anchor_only"] = auditor.audit_model(model, d2i, use_flow=False)

    print("\n=== 5-Protocol Biological DEG Audit [%s_%s] ===" % (args.dataset, args.split))
    print("%-22s | sc   | Off50  | OffExpr | Up25 p_d / sign / mse   | Bal50 p_d / sign / mse  | Expr50 p_d / sign" % "Method")
    print("-" * 116)
    for name, res in results.items():
        p = res["protocols"]
        print(
            "%-22s | %.2f | %.4f | %7.4f | %.4f / %.2f / %7.4f | %.4f / %.2f / %7.4f | %.4f / %.2f"
            % (
                name,
                res["sc_var_med"],
                p["official_50"]["p_d_de"],
                p["official_expr"]["p_d_de"] if p["official_expr"] else 0.0,
                p["upreg_25"]["p_d_de"], p["upreg_25"]["sign_acc"], p["upreg_25"]["mse_de"],
                p["balanced_50"]["p_d_de"], p["balanced_50"]["sign_acc"], p["balanced_50"]["mse_de"],
                p["expressed_50"]["p_d_de"], p["expressed_50"]["sign_acc"],
            )
        )

    save_json(results, args.out)
    print("\nSaved audit JSON to %s" % args.out)


if __name__ == "__main__":
    main()
