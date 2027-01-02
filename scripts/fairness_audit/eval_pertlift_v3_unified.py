#!/usr/bin/env python3
"""Unified Strict Native Benchmark Evaluation of PertLift v3 (Zero-Leakage).

Evaluates the final recommended PertLift v3 architecture under the EXACT SAME
`split_sha256` contract and `CleanDEGAuditor` GPU evaluator (`evaluate_fairness_unified`)
used by `results/baselines_native/matched_s1327.csv`, enabling exact apples-to-apples
comparison of PertLift v3 against PertLift v2 and all 7 native upstream baselines
(scGen, CellOT, CellFlow, CRISP, PRnet, chemCPA, Squidiff) + reference baselines
on every standard metric (R², R²_de50, R²_de100, PCC_de50, MSE_de50, PrΔ_de50,
Sp_de50, SignAcc, Sinkhorn, Energy, SC Var, CovFrob, Up25 PrΔ, Bal50 PrΔ).

Pre-specified PertLift v3 deployment rule (strictly zero outer test peeking):
  1. Frozen two-stage PertLift base checkpoint (`results/baselines_native/celldrift/`).
  2. Version I Output-Space Reliability Shrinkage:
       q_cal = q_shared_strict + alpha_{c,d} * (q_full - q_shared_strict)
     with zero-leakage Nested LOCO alpha_{c,d}:
       - A5_factorized when outer training context diversity K_ctx >= 4
         (tahoe_clean3, tahoe_rep, tahoe_crossplate, neurips)
       - Automatic fallback to 3-param A3_dual_distance when K_ctx <= 3
         (sciplex3 K=2, gbm K=3).
  3. Exact-Mean Analytical Lifting + frozen 4-step midpoint Subspace Flow
     + zero-retraining Exact-Mean Recalibration (`flow_exact_mean_recal`),
     guaranteeing non-negativity and zero post-ReLU mean drift.

Does NOT modify `results/baselines_native/`; outputs to
`outputs/section7_reliability/benchmark_v3/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "scripts" / "baseline"
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import (  # noqa: E402
    CellDriftModel,
    DATASET_PRESETS,
    load_dataset_and_drugs,
)
from celldrift.metrics import CleanDEGAuditor, PerturbationEvaluator  # noqa: E402
from celldrift.reliability import encode_strict_components  # noqa: E402
from celldrift.transport import exact_mean_transport  # noqa: E402
from common import resolve_data_paths  # noqa: E402
from protocol import RESULTS, contract, verify  # noqa: E402
from audit_metrics import evaluate_fairness_unified, save_audit_result  # noqa: E402
from train_reliability_calibrator import (  # noqa: E402
    attach_drug_ooc_val_features,
    train_all_calibrators_on_ooc,
)

CACHE_DIR = ROOT / "outputs" / "section7_reliability" / "caches"
OOC_DIR = ROOT / "outputs" / "section7_reliability" / "ooc_calibration"
PRED_DIR = ROOT / "outputs" / "section7_reliability" / "predictions"
OUT_DIR = ROOT / "outputs" / "section7_reliability" / "benchmark_v3"


# Pre-specified gate & inner calibration regime per dataset (strictly from outer train K_ctx / task)
def _v3_spec(ds: str, sp: str) -> Tuple[str, str]:
    if ds == "tahoe_crossplate" and sp == "split_dual_f2":
        return "A5_factorized", "dual_unseen_only"
    if ds == "tahoe_crossplate" and sp == "split_newdrug":
        return "A5_factorized", "unseen_drug_only"
    if ds in ("sciplex3", "gbm"):
        # Low training context diversity (K_ctx <= 3): automatic fallback to 3-param A3_dual_distance
        return "A3_dual_distance", "unseen_ctx_only"
    return "A5_factorized", "unseen_ctx_only"


def _load_alpha_lookup(ds: str, sp: str, seed: int) -> Tuple[Dict[Tuple[str, str, float], float], str, str]:
    gate_name, regime = _v3_spec(ds, sp)
    feat_p = CACHE_DIR / f"{ds}_{sp}_s{seed}" / "features.parquet"
    pg_p = PRED_DIR / f"{ds}_{sp}_s{seed}_output_space_refB_de50_{regime}_per_group.parquet"

    df_feat = pd.read_parquet(feat_p)
    df_pg = pd.read_parquet(pg_p)
    col = f"alpha_{gate_name}"
    assert col in df_pg.columns, f"Missing {col} in {pg_p}"

    comb_to_alpha = dict(zip(df_pg["comb"].astype(str), df_pg[col].to_numpy(dtype=float)))

    # If df_feat has additional OOD groups (specifically P6- unseen groups on tahoe_rep:split2),
    # predict their exact zero-leakage alpha using the identical inner-LOCO calibrator.
    missing_mask = ~df_feat["comb"].astype(str).isin(comb_to_alpha)
    if missing_mask.any():
        ooc_p = OOC_DIR / f"{ds}_{sp}_s{seed}" / "calibration_data.parquet"
        df_ooc = pd.read_parquet(ooc_p)
        df_ooc_aug, df_feat_aug = attach_drug_ooc_val_features(
            df_ooc, df_feat.copy(), ref_tag="refB", panel="de50"
        )
        bundle = train_all_calibrators_on_ooc(
            df_ooc_aug,
            ref_tag="refB",
            panel="de50",
            loss_type="direct_risk",
            version="output_space",
            regime_filter=regime,
            seed=seed,
            gate_keys=[gate_name],
        )
        pred_all = bundle["fitted_gates"][gate_name].predict_alpha(df_feat_aug)
        # Sanity check exact agreement on overlapping groups
        ov_idx = np.flatnonzero(~missing_mask.to_numpy())
        ov_ref = np.array([comb_to_alpha[str(df_feat["comb"].iloc[i])] for i in ov_idx], dtype=float)
        max_diff = float(np.max(np.abs(pred_all[ov_idx] - ov_ref)))
        print(f"  [Info] Filled {int(missing_mask.sum())} extra OOD groups via exact inner LOCO "
              f"(overlap max|diff|={max_diff:.2e})", flush=True)
        for i in np.flatnonzero(missing_mask.to_numpy()):
            comb_to_alpha[str(df_feat["comb"].iloc[i])] = float(np.clip(pred_all[i], 0.0, 1.0))

    lookup: Dict[Tuple[str, str, float], float] = {}
    for _, row in df_feat.iterrows():
        key = (str(row["cell_type"]), str(row["drug"]), round(float(row["dose"]), 6))
        lookup[key] = float(np.clip(comb_to_alpha[str(row["comb"])], 0.0, 1.0))
    return lookup, gate_name, regime


@torch.no_grad()
def predict_pertlift_v3_pool(
    model: CellDriftModel,
    X_c: np.ndarray,
    FM_c: np.ndarray,
    drug_id: int,
    dose: float,
    alpha_val: float,
    device: torch.device,
    steps: int = 4,
    batch_size: int = 512,
) -> np.ndarray:
    """PertLift v3 inference: Version I Output-Space Shrinkage + Flow + Exact-Mean Recalibration."""
    X_t = torch.as_tensor(X_c, dtype=torch.float32, device=device)
    FM_t = torch.as_tensor(FM_c, dtype=torch.float32, device=device)
    N = X_t.shape[0]
    mu0 = X_t.mean(dim=0, keepdim=True)  # [1, G]

    # 1. Version I Output-Space Reliability Shrinkage (strictly invariant drug encoding)
    comp = encode_strict_components(model, FM_t, drug_id, dose, respect_drug_alpha=True)
    q_shared = F.relu(mu0 + comp["delta_shared_strict"].unsqueeze(0))
    q_full = F.relu(mu0 + comp["delta_ungated"].unsqueeze(0))
    a_scalar = float(np.clip(alpha_val, 0.0, 1.0))
    q_cal = q_shared + a_scalar * (q_full - q_shared)  # nonnegative by convexity

    # 2. Exact-Mean Analytical Lifting
    x_anc_all = exact_mean_transport(X_t, mu0, q_cal)

    # 3. Frozen 4-step Midpoint Subspace Flow + Zero-Retraining Exact-Mean Recalibration
    e0_norm = F.normalize(FM_t, p=2, dim=-1)
    d_t = torch.tensor([drug_id], dtype=torch.long, device=device)
    ds_t = torch.tensor([float(dose)], dtype=torch.float32, device=device)
    h_d = model.encode_drug(d_t, ds_t, struct_only=False)
    a_dr = model.compute_drug_manifold_alpha(d_t).to(dtype=X_t.dtype)
    a_joint = torch.full((N, 1), a_scalar, device=device, dtype=X_t.dtype) * a_dr

    h_c = model.fm_encoder(e0_norm)
    gamma, beta = model.cell_to_film(h_c).chunk(2, dim=-1)
    h_int = (1.0 + a_joint * 0.5 * torch.tanh(gamma)) * h_d + a_joint * 0.5 * torch.tanh(beta)

    dt = 1.0 / max(int(steps), 1)
    dz_all = []
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        x0 = X_t[st:ed]
        x_anc = x_anc_all[st:ed]
        h_b = h_int[st:ed]
        a_b = a_joint[st:ed]
        B = ed - st
        z0 = (x0 - mu0) @ model.pca_basis
        z_anc = (x_anc - mu0) @ model.pca_basis
        z_cur = z0.clone()
        dz_refine = torch.zeros_like(z0)
        base_z = z_anc - z0
        for s in range(steps):
            ts = torch.full((B,), s * dt, device=device, dtype=x0.dtype)
            v1 = a_b * model.subspace_vel(torch.cat([z_cur, h_b, model.time_emb(ts)], dim=-1))
            tm = torch.full((B,), (s + 0.5) * dt, device=device, dtype=x0.dtype)
            z_mid = z_cur + 0.5 * dt * (base_z + v1)
            v2 = a_b * model.subspace_vel(torch.cat([z_mid, h_b, model.time_emb(tm)], dim=-1))
            z_cur = z_cur + dt * (base_z + v2)
            dz_refine = dz_refine + dt * v2
        dz_all.append(dz_refine)
    dz_cat = torch.cat(dz_all, dim=0)

    x_raw = F.relu(x_anc_all + dz_cat @ model.pca_basis.T)
    x_hat = exact_mean_transport(x_raw, x_raw.mean(dim=0, keepdim=True), q_cal)
    return x_hat.detach().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True, help="List of dataset:split specs")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(2)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cd_dir = RESULTS / "celldrift"

    # Group jobs by dataset to load each h5ad only once
    by_ds: Dict[str, List[str]] = {}
    for j in args.jobs:
        ds, sp = j.split(":", 1)
        by_ds.setdefault(ds, []).append(sp)

    for ds, splits in by_ds.items():
        cfg = DATASET_PRESETS[ds]
        h5_p, emb_p = resolve_data_paths(ds)
        print(f"\n[Load] {ds} from {h5_p}", flush=True)
        adata, d2i, _ = load_dataset_and_drugs(
            h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
        )
        for sp_key in splits:
            out_json = OUT_DIR / f"pertlift_v3_{ds}_{sp_key}_s{args.seed}.json"
            if out_json.exists() and not args.overwrite:
                print(f"[Skip] {out_json.name} exists", flush=True)
                continue

            _, split_info = contract(adata, cfg, ds, sp_key, args.seed)
            ckpt_p = cd_dir / f"celldrift_{ds}_{sp_key}_s{args.seed}.pt"
            model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
            model = model.to(device).eval()
            verify(split_info, extra["split_info"])
            d2i_m = extra["drug_to_idx"]
            tr_sec = extra["train_elapsed_sec"]

            alpha_lookup, gate_name, regime = _load_alpha_lookup(ds, sp_key, args.seed)
            print(
                f"\n=== [Eval PertLift v3] {ds}:{sp_key} (s{args.seed}) | gate={gate_name} | regime={regime} | n_alpha={len(alpha_lookup)} ===",
                flush=True,
            )

            ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))
            aud = CleanDEGAuditor(ev, seed=args.seed)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            missing_hits = [0]

            def _v3_pred(Xc, FMc, drug, dose, ct, _m=model, _d=d2i_m, _amap=alpha_lookup):
                k = (str(ct), str(drug), round(float(dose), 6))
                if k not in _amap:
                    missing_hits[0] += 1
                    raise KeyError(f"Missing calibrated alpha for {k}")
                return predict_pertlift_v3_pool(
                    _m, Xc, FMc, _d[drug], dose, _amap[k], device=device, steps=4
                )

            s, pg = evaluate_fairness_unified(
                adata,
                cfg,
                sp_key,
                _v3_pred,
                method_name=f"PertLift v3 ({gate_name})",
                seed=args.seed,
                strict_ood=True,
                device=str(device),
                eval_splits=("ood",),
                run_clean_deg=True,
                evaluator=ev,
                auditor=aud,
                extra_meta={
                    "family": "pertlift_v3",
                    "v3_gate": gate_name,
                    "v3_regime": regime,
                    "v3_flow_postproc": "exact_mean_recal",
                    "train_elapsed_sec": tr_sec,
                    "n_params": n_params,
                },
            )
            r = save_audit_result(s, out_json, per_group=pg)
            print(
                f"  DONE {ds}:{sp_key} | R2={r['r2_all']:.4f} R2_de50={r['r2_de50']:.4f} "
                f"R2_de100={r['r2_de100']:.4f} PCC50={r['pcc_de50']:.4f} MSE50={r['mse_de50']:.4f} "
                f"PrD={r['pr_delta_de50']:.4f} Sp={r['sp_delta_de50']:.4f} Sign={r['sign_acc_de50']:.3f} "
                f"Sink={r['sinkhorn_de50']:.2f} En={r['energy_de50']:.4f} SCVar={r['sc_var']:.2f} CovF={r['cov_frob_err_de']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
