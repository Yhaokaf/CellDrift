"""CellDrift and the reference predictors from scripts/baseline/common.py."""

from __future__ import annotations

import argparse
from protocol import contract, verify, RESULTS
import sys
from pathlib import Path

import numpy as np
import torch

CELLDRIFT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = CELLDRIFT_ROOT / "scripts" / "baseline"
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(CELLDRIFT_ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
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
from celldrift.metrics import CleanDEGAuditor, PerturbationEvaluator  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import resolve_data_paths  # noqa: E402
from audit_metrics import evaluate_fairness_unified, save_audit_result  # noqa: E402


ALL_SPLITS = {
    "neurips": ["split", "split2", "split3"],
    "sciplex3": ["split", "split2", "split3", "split_drugs", "split_drugs2", "split_drugs3"],
    "tahoe_plate3": ["split", "split2", "split3", "split_drugs"],
    "tahoe_clean3": ["split", "split2", "split3", "split4", "split5"],
    "tahoe_rep": ["split", "split2", "split3"],
    "tahoe_crossplate": ["split_newdrug", "split_dual_f1", "split_dual_f2", "split_dual_f3"],
    "gbm": ["split1", "split2", "split3", "split4"],
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["neurips", "sciplex3", "tahoe_plate3", "gbm"])
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--train-missing-celldrift", action="store_true")
    ap.add_argument("--stage1-steps", type=int, default=None)
    ap.add_argument("--stage2-steps", type=int, default=None)
    ap.add_argument("--n-groups", type=int, default=None)
    ap.add_argument("--legacy-drug-encoder", action="store_true", help="Disable v2 ECFP4/FCFP4 + Tanimoto drug encoder.")
    ap.add_argument("--skip-refs", action="store_true", help="Skip No-Change / Naive / Drug-Blind reference runs.")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cd_dir = RESULTS / "celldrift"
    ref_dir = RESULTS / "refs"
    cd_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        cfg = DATASET_PRESETS[ds]
        h5_p, emb_p = resolve_data_paths(ds)
        adata, d2i, drug_emb = load_dataset_and_drugs(
            h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
        )
        drug_fp = (
            None
            if args.legacy_drug_encoder
            else build_drug_fingerprints(adata, d2i, cfg, radius=2, n_bits=1024, include_fcfp=True)
        )
        splits = args.splits if args.splits else ALL_SPLITS[ds]
        for sp_key in splits:
            _, split_info = contract(adata, cfg, ds, sp_key, args.seed)
            print(f"\n=== [Eval Refs + CellDrift v2] {ds}:{sp_key} (s{args.seed}) ===", flush=True)
            ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))
            aud = CleanDEGAuditor(ev, seed=args.seed)

            # 1. CellDrift (Full)
            cd_json = cd_dir / f"celldrift_v2_{ds}_{sp_key}_s{args.seed}.json"
            if (not cd_json.exists()) or args.overwrite:
                ckpt_p = cd_dir / f"celldrift_{ds}_{sp_key}_s{args.seed}.pt"
                tr_sec = None
                if ckpt_p.exists():
                    model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
                    model = model.to(device).eval()
                    verify(split_info, extra["split_info"])
                    tr_sec = extra["train_elapsed_sec"]
                    d2i_m = extra["drug_to_idx"]
                elif args.train_missing_celldrift:
                    set_seed(args.seed)
                    centroids = compute_manifold_centroids(
                        adata, cfg=cfg, split_key=sp_key, strict_ood=True
                    )
                    pca_b = fit_train_pca(
                        adata, cfg=cfg, split_key=sp_key, rank=128, strict_ood=True, seed=args.seed
                    )
                    sampler = StrictZeroShotSampler(
                        adata, d2i, cfg=cfg, split_key=sp_key, strict_ood=True, seed=args.seed
                    )
                    train_drug_ids = get_train_drug_ids(sampler)
                    is_large_multi = len(sampler.groups) > 6000
                    s1 = args.stage1_steps if args.stage1_steps is not None else (800 if is_large_multi else 500)
                    s2 = args.stage2_steps if args.stage2_steps is not None else (3200 if is_large_multi else 2500)
                    ng = args.n_groups if args.n_groups is not None else (16 if is_large_multi else 8)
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
                    trainer = CellDriftTrainer(
                        model, cfg=TrainConfig(stage1_steps=s1, stage2_steps=s2, n_groups=ng), device=device
                    )
                    st = trainer.fit(sampler, run_label=f"CellDrift v2 [{ds}:{sp_key}]")
                    tr_sec = float(st["train_elapsed_sec"])
                    ckpt_out = cd_dir / f"celldrift_{ds}_{sp_key}_s{args.seed}.pt"
                    model.save_checkpoint(
                        str(ckpt_out),
                        extra={
                            "split_info": split_info,
                            "train_elapsed_sec": tr_sec,
                            "drug_to_idx": d2i,
                            "train_drug_ids": train_drug_ids,
                            "drug_encoder": "legacy_rdkit" if args.legacy_drug_encoder else "v2_rdkit_ecfp4_fcfp4_tanimoto",
                            "train_cfg": {"stage1_steps": s1, "stage2_steps": s2, "n_groups": ng},
                            "dataset": ds,
                            "split": sp_key,
                            "seed": args.seed,
                        },
                    )
                    model.eval()
                    d2i_m = d2i
                else:
                    print(f"No native checkpoint for {ds}/{sp_key}. Scoring references only.")
                    model = None

                if model is not None:
                    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

                    def _cd_pred(Xc, FMc, drug, dose, ct, _m=model, _d=d2i_m):
                        return _m.predict_pool(
                            Xc, FMc, _d[drug], dose, device=device, use_flow=True, steps=4
                        )

                    s, pg = evaluate_fairness_unified(
                        adata,
                        cfg,
                        sp_key,
                        _cd_pred,
                        method_name="CellDrift (Full)",
                        seed=args.seed,
                        strict_ood=True,
                        device=str(device),
                        eval_splits=("ood",),
                        run_clean_deg=True,
                        evaluator=ev,
                        auditor=aud,
                        extra_meta={
                            "family": "celldrift",
                            "train_elapsed_sec": tr_sec,
                            "n_params": n_params,
                        },
                    )
                    r = save_audit_result(s, cd_json, per_group=pg)
                    print(r, flush=True)

            # 2. No-Change Control, Naive Additive, Drug-Blind 0.5x
            if args.skip_refs:
                continue
            nc_json = ref_dir / f"no_change_{ds}_{sp_key}_s{args.seed}.json"
            na_json = ref_dir / f"naive_additive_{ds}_{sp_key}_s{args.seed}.json"
            db_json = ref_dir / f"drug_blind_0.5x_{ds}_{sp_key}_s{args.seed}.json"
            naive_map = ev.train_drug_deltas
            if (not nc_json.exists()) or args.overwrite:
                s, pg = evaluate_fairness_unified(
                    adata,
                    cfg,
                    sp_key,
                    lambda Xc, FMc, d, ds_, ct: Xc.copy(),
                    method_name="No-Change Control",
                    seed=args.seed,
                    strict_ood=True,
                    device=str(device),
                    eval_splits=("ood",),
                    run_clean_deg=True,
                    evaluator=ev,
                    auditor=aud,
                    extra_meta={"family": "no_change", "train_elapsed_sec": 0.0, "n_params": 0},
                )
                r = save_audit_result(s, nc_json, per_group=pg)
                print(r, flush=True)

            if (not na_json.exists()) or args.overwrite:

                def _na_pred(Xc, FMc, drug, dose, ct, _m=naive_map, _cfg=cfg):
                    k = f"{drug}_{dose}" if _cfg.additive_key == "drug_dose_name" else drug
                    if k not in _m:
                        return Xc
                    delta = _m[k]
                    return np.maximum(Xc + delta[None, :], 0.0).astype(np.float32)

                s, pg = evaluate_fairness_unified(
                    adata,
                    cfg,
                    sp_key,
                    _na_pred,
                    method_name="Naive Additive",
                    seed=args.seed,
                    strict_ood=True,
                    device=str(device),
                    eval_splits=("ood",),
                    run_clean_deg=True,
                    evaluator=ev,
                    auditor=aud,
                    extra_meta={"family": "naive_additive", "train_elapsed_sec": 0.0, "n_params": 0},
                )
                r = save_audit_result(s, na_json, per_group=pg)
                print(r, flush=True)

            if not db_json.exists() or args.overwrite:

                def _db_pred(Xc, FMc, drug, dose, ct):
                    return 0.5 * Xc

                s, pg = evaluate_fairness_unified(
                    adata,
                    cfg,
                    sp_key,
                    _db_pred,
                    method_name="Drug-Blind 0.5x",
                    seed=args.seed,
                    strict_ood=True,
                    device=str(device),
                    eval_splits=("ood",),
                    run_clean_deg=True,
                    evaluator=ev,
                    auditor=aud,
                    extra_meta={"family": "drug_blind", "train_elapsed_sec": 0.0, "n_params": 0},
                )
                r = save_audit_result(s, db_json, per_group=pg)
                print(r, flush=True)


if __name__ == "__main__":
    main()
