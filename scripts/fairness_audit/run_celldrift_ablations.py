#!/usr/bin/env python3
"""Mechanistic Ablation Study for CellDrift v2 on Plan A Benchmarks.

Evaluates 8 strictly matched variants on the exact same strict OOD splits and CleanDEGAuditor:
  1. CellDrift v2 (Full)                          [loaded from native checkpoint]
  2. w/o Subspace Flow (Exact-Mean Anchor Only)   [use_flow=False; exact because Branch B is detached]
  3. w/o Exact-Mean Anchor (128-PCA Direct Recon) [replaces X_anchor with 128-PCA projection of X_anchor]
  4. w/o Cell Manifold Gating (ood_tau=0)         [exact: alpha_cell=1 during training]
  5. w/o Drug Manifold Gating (drug_ood_tau=0)    [exact: alpha_drug=1 during training]
  6. w/o scGPT FiLM Interaction (Shared-Only)     [delta_shared only, no FM conditioning]
  7. w/o Stage-1 Shared Warmup (Joint Training)   [retrained from scratch with stage1_steps=0]
  8. w/o v2 Chemical Encoder (Legacy RDKit-Only)  [retrained from scratch with drug_fp_matrix=None]

Outputs are saved strictly under `results/baselines_native/plan_a_ablations/` (never touching main tables).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Dict, List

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
from celldrift.transport import exact_mean_transport  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import resolve_data_paths  # noqa: E402
from audit_metrics import evaluate_fairness_unified, save_audit_result  # noqa: E402
from protocol import RESULTS, contract, verify  # noqa: E402


@torch.no_grad()
def predict_shared_only(model: CellDriftModel, Xc_np, FMc_np, drug_id: int, dose: float, device: torch.device):
    X_c = torch.from_numpy(np.asarray(Xc_np, dtype=np.float32)).to(device)
    FM_c = torch.from_numpy(np.asarray(FMc_np, dtype=np.float32)).to(device)
    N = X_c.shape[0]
    mu0 = X_c.mean(dim=0, keepdim=True)
    deltas = []
    for st in range(0, N, 512):
        ed = min(st + 512, N)
        n = ed - st
        d, _, _ = model.encode(
            FM_c[st:ed],
            torch.full((n,), drug_id, dtype=torch.long, device=device),
            torch.full((n,), dose, dtype=torch.float32, device=device),
            is_ctrl=None,
            stage1_shared_only=True,
        )
        deltas.append(d)
    delta_pool = torch.cat(deltas, dim=0).mean(dim=0, keepdim=True)
    mu_hat = F.relu(mu0 + delta_pool)
    return exact_mean_transport(X_c, mu0, mu_hat).cpu().numpy()


@torch.no_grad()
def predict_pca_direct_recon(model: CellDriftModel, Xc_np, FMc_np, drug_id: int, dose: float, device: torch.device, pca_mean_t: torch.Tensor):
    """Replace full-gene X_anchor residual with direct 128-dim PCA inverse reconstruction (CellFlow/Squidiff style)."""
    Y_full = model.predict_pool_tensor(
        torch.from_numpy(np.asarray(Xc_np, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(FMc_np, dtype=np.float32)).to(device),
        drug_id=drug_id,
        dose=dose,
        use_flow=True,
        steps=4,
    )
    # Project predicted cells into train-only 128-dim PCA basis and reconstruct directly
    Z = (Y_full - pca_mean_t) @ model.pca_basis
    Y_pca = F.relu(pca_mean_t + Z @ model.pca_basis.T)
    return Y_pca.cpu().numpy()


def run_dataset_split(ds: str, sp_key: str, seed: int, device: torch.device, out_dir: Path, overwrite: bool = False) -> List[Dict]:
    cfg = DATASET_PRESETS[ds]
    h5_p, emb_p = resolve_data_paths(ds)
    adata, d2i, drug_emb = load_dataset_and_drugs(
        h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
    )
    drug_fp = build_drug_fingerprints(adata, d2i, cfg, radius=2, n_bits=1024, include_fcfp=True)
    _, split_info = contract(adata, cfg, ds, sp_key, seed)
    ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))
    aud = CleanDEGAuditor(ev, seed=seed)

    # Load native Full CellDrift v2 checkpoint
    ckpt_p = RESULTS / "celldrift" / f"celldrift_{ds}_{sp_key}_s{seed}.pt"
    full_model, extra = CellDriftModel.from_checkpoint(str(ckpt_p), map_location=str(device))
    full_model = full_model.to(device).eval()
    verify(split_info, extra["split_info"])
    d2i_m = extra["drug_to_idx"]
    tr_sec_full = float(extra["train_elapsed_sec"])

    # Compute strict train-only gene mean for PCA direct reconstruction ablation
    tr_mask = adata.obs[sp_key].astype(str).values == "train"
    X_tr = adata.X[tr_mask]
    pca_mean = np.asarray(X_tr.mean(axis=0)).reshape(1, -1).astype(np.float32)
    pca_mean_t = torch.from_numpy(pca_mean).to(device)

    rows = []

    def eval_variant(tag: str, label: str, pred_fn, tr_sec: float, n_params: int):
        jp = out_dir / f"ablation_{tag}_{ds}_{sp_key}_s{seed}.json"
        if jp.exists() and not overwrite:
            d = json.loads(jp.read_text())
            print(f"[cached] {ds}:{sp_key} | {label}", flush=True)
        else:
            print(f"[eval] {ds}:{sp_key} | {label} ...", flush=True)
            set_seed(seed)
            d, pg = evaluate_fairness_unified(
                adata,
                cfg,
                sp_key,
                pred_fn,
                method_name=label,
                seed=seed,
                strict_ood=True,
                device=str(device),
                eval_splits=("ood",),
                run_clean_deg=True,
                evaluator=ev,
                auditor=aud,
                extra_meta={"family": "celldrift_ablation", "ablation_tag": tag, "train_elapsed_sec": tr_sec, "n_params": n_params},
            )
            save_audit_result(d, jp, per_group=pg)
        s = d["ood"]
        aud_m = d.get("clean_deg_audit", {})
        rows.append(
            {
                "dataset": ds,
                "split": sp_key,
                "tag": tag,
                "variant": label,
                "n_groups": s.get("n_groups", 0),
                "r2_all": s.get("r2score", np.nan),
                "r2_de50": s.get("r2score_de", np.nan),
                "r2_de100": s.get("r2score_de100", np.nan),
                "pcc_de50": s.get("pearson_de", np.nan),
                "mse_de": s.get("mse_de", np.nan),
                "pr_delta": s.get("pearson_delta_de", np.nan),
                "sp_delta": s.get("spearman_delta_de", np.nan),
                "sign_acc": s.get("sign_acc_de", np.nan),
                "energy": s.get("energy_de", np.nan),
                "sinkhorn": s.get("sinkhorn_de", np.nan),
                "sc_var": s.get("var_ratio_de_med", np.nan),
                "cov_frob": s.get("cov_frob_err_de", np.nan),
                "corr_mae": s.get("gene_corr_mae_de", np.nan),
                "up25_pr": aud_m.get("up25_pearson_delta_mean", aud_m.get("up25_pearson_delta", np.nan)),
                "train_sec": d.get("train_elapsed_sec", tr_sec),
            }
        )

    n_params_full = sum(p.numel() for p in full_model.parameters() if p.requires_grad)

    # 1. Full CellDrift v2 (load existing JSON directly if present)
    full_json = RESULTS / "celldrift" / f"celldrift_v2_{ds}_{sp_key}_s{seed}.json"
    if full_json.exists():
        d_full = json.loads(full_json.read_text())
        s = d_full["ood"]
        aud_m = d_full.get("clean_deg_audit", {})
        rows.append(
            {
                "dataset": ds,
                "split": sp_key,
                "tag": "full",
                "variant": "CellDrift v2 (Full)",
                "n_groups": s.get("n_groups", 0),
                "r2_all": s.get("r2score", np.nan),
                "r2_de50": s.get("r2score_de", np.nan),
                "r2_de100": s.get("r2score_de100", np.nan),
                "pcc_de50": s.get("pearson_de", np.nan),
                "mse_de": s.get("mse_de", np.nan),
                "pr_delta": s.get("pearson_delta_de", np.nan),
                "sp_delta": s.get("spearman_delta_de", np.nan),
                "sign_acc": s.get("sign_acc_de", np.nan),
                "energy": s.get("energy_de", np.nan),
                "sinkhorn": s.get("sinkhorn_de", np.nan),
                "sc_var": s.get("var_ratio_de_med", np.nan),
                "cov_frob": s.get("cov_frob_err_de", np.nan),
                "corr_mae": s.get("gene_corr_mae_de", np.nan),
                "up25_pr": aud_m.get("up25_pearson_delta_mean", aud_m.get("up25_pearson_delta", np.nan)),
                "train_sec": d_full.get("train_elapsed_sec", tr_sec_full),
            }
        )
    else:
        eval_variant(
            "full",
            "CellDrift v2 (Full)",
            lambda Xc, FMc, d, ds_, ct: full_model.predict_pool(Xc, FMc, d2i_m[d], ds_, device=device, use_flow=True, steps=4),
            tr_sec_full,
            n_params_full,
        )

    # 2. w/o Subspace Flow (Exact-Mean Anchor Only)
    eval_variant(
        "no_flow",
        "w/o Subspace Flow (Anchor Only)",
        lambda Xc, FMc, d, ds_, ct: full_model.predict_pool(Xc, FMc, d2i_m[d], ds_, device=device, use_flow=False),
        tr_sec_full,
        n_params_full,
    )

    # 3. w/o Exact-Mean Anchor (128-PCA Direct Recon)
    eval_variant(
        "pca_direct",
        "w/o Anchor Residual (128-PCA Recon)",
        lambda Xc, FMc, d, ds_, ct: predict_pca_direct_recon(full_model, Xc, FMc, d2i_m[d], ds_, device, pca_mean_t),
        tr_sec_full,
        n_params_full,
    )

    # 4. w/o Cell Manifold Gating (ood_tau=0)
    m_no_cell_gate = copy.deepcopy(full_model).to(device).eval()
    m_no_cell_gate.ood_tau = 0.0
    eval_variant(
        "no_cell_gate",
        "w/o Cell Manifold Gating (tau_c=0)",
        lambda Xc, FMc, d, ds_, ct: m_no_cell_gate.predict_pool(Xc, FMc, d2i_m[d], ds_, device=device, use_flow=True, steps=4),
        tr_sec_full,
        n_params_full,
    )
    del m_no_cell_gate

    # 5. w/o Drug Manifold Gating (drug_ood_tau=0)
    m_no_drug_gate = copy.deepcopy(full_model).to(device).eval()
    m_no_drug_gate.drug_ood_tau = 0.0
    eval_variant(
        "no_drug_gate",
        "w/o Drug Manifold Gating (tau_d=0)",
        lambda Xc, FMc, d, ds_, ct: m_no_drug_gate.predict_pool(Xc, FMc, d2i_m[d], ds_, device=device, use_flow=True, steps=4),
        tr_sec_full,
        n_params_full,
    )
    del m_no_drug_gate

    # 6. w/o scGPT FM Conditioning (Shared Drug Head Only)
    eval_variant(
        "no_fm_shared",
        "w/o scGPT FiLM (Shared Head Only)",
        lambda Xc, FMc, d, ds_, ct: predict_shared_only(full_model, Xc, FMc, d2i_m[d], ds_, device),
        tr_sec_full,
        n_params_full,
    )

    # Shared setup for retrained ablations (7 & 8)
    def train_and_eval(tag: str, label: str, use_fp: bool, stage1_zero: bool):
        jp = out_dir / f"ablation_{tag}_{ds}_{sp_key}_s{seed}.json"
        if jp.exists() and not overwrite:
            eval_variant(tag, label, None, 0.0, 0)
            return
        print(f"[train] {ds}:{sp_key} | {label} ...", flush=True)
        set_seed(seed)
        centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=sp_key, strict_ood=True)
        pca_b = fit_train_pca(adata, cfg=cfg, split_key=sp_key, rank=128, strict_ood=True, seed=seed)
        sampler = StrictZeroShotSampler(adata, d2i, cfg=cfg, split_key=sp_key, strict_ood=True, seed=seed)
        train_drug_ids = get_train_drug_ids(sampler)
        is_large_multi = len(sampler.groups) > 6000
        s1 = 0 if stage1_zero else (800 if is_large_multi else 500)
        s2 = (4000 if is_large_multi else 3000) if stage1_zero else (3200 if is_large_multi else 2500)
        ng = 16 if is_large_multi else 8
        model = CellDriftModel(
            num_genes=adata.shape[1],
            num_drugs=len(d2i),
            drug_emb_matrix=drug_emb,
            train_centroids=centroids,
            pca_basis=pca_b,
            ood_tau=25.0,
            train_drug_ids=train_drug_ids,
            drug_fp_matrix=(drug_fp if use_fp else None),
        ).to(device)
        trainer = CellDriftTrainer(model, cfg=TrainConfig(stage1_steps=s1, stage2_steps=s2, n_groups=ng), device=device)
        st = trainer.fit(sampler, run_label=f"Ablation[{tag}] {ds}:{sp_key}")
        tr_sec = float(st["train_elapsed_sec"])
        model.eval()
        n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        eval_variant(
            tag,
            label,
            lambda Xc, FMc, d, ds_, ct, _m=model: _m.predict_pool(Xc, FMc, d2i[d], ds_, device=device, use_flow=True, steps=4),
            tr_sec,
            n_p,
        )
        del model
        torch.cuda.empty_cache()

    # 7. w/o Stage-1 Shared Warmup (Joint from step 0, same total 4000 steps)
    train_and_eval("no_stage1", "w/o Stage-1 Shared Warmup (Joint)", use_fp=True, stage1_zero=True)

    # 8. w/o v2 Chemical Encoder (Legacy RDKit-Only)
    train_and_eval("legacy_rdkit", "w/o v2 Chem Encoder (Legacy RDKit)", use_fp=False, stage1_zero=False)

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "plan_a_ablations")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--targets",
        nargs="+",
        default=["tahoe_clean3:split2", "tahoe_crossplate:split_newdrug"],
    )
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict] = []
    for t in args.targets:
        ds, sp = t.split(":")
        all_rows.extend(run_dataset_split(ds, sp, args.seed, device, args.out_dir, overwrite=args.overwrite))

    df = pd.DataFrame(all_rows)
    csv_p = args.out_dir / f"celldrift_v2_ablations_s{args.seed}.csv"
    df.to_csv(csv_p, index=False)

    md = [f"# CellDrift v2 Mechanistic Component Ablation Study (seed={args.seed})\n"]
    for t in args.targets:
        ds, sp = t.split(":")
        sub = df[(df["dataset"] == ds) & (df["split"] == sp)]
        md.append(f"## `{ds}:{sp}` ({int(sub['n_groups'].iloc[0])} OOD groups)\n")
        md.append("| Variant | R² ↑ | R²_de50 ↑ | PCC_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | SignAcc ↑ | Energy ↓ | SC Var | CovFrob ↓ | CorrMAE ↓ | Up25 PrΔ ↑ |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in sub.iterrows():
            md.append(
                f"| {r['variant']} | {r['r2_all']:.4f} | {r['r2_de50']:.4f} | {r['pcc_de50']:.4f} | "
                f"{r['mse_de']:.4f} | {r['pr_delta']:.4f} | {r['sign_acc']:.3f} | {r['energy']:.4f} | "
                f"{r['sc_var']:.2f} | {r['cov_frob']:.3f} | {r['corr_mae']:.4f} | {r['up25_pr']:.4f} |"
            )
        md.append("")
    md_p = args.out_dir / f"celldrift_v2_ablations_s{args.seed}.md"
    md_p.write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {md_p}\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
