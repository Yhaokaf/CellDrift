#!/usr/bin/env python3
"""Fast Zero-Retrain P0 Fairness Diagnostics on Representative Splits (split2).

Runs on existing checkpoints/caches + strict train-only PCA to get immediate ground-truth
answers to the three P0 audit hypotheses BEFORE launching full retraining:
  1. P0-1 CRISP Inference Embedding Audit (neurips:split2 & sciplex3:split2):
       - CRISP Official Original Protocol (official pretrained weights + per-cell X_scGPT)
       - CRISP Strict + Per-Cell X_scGPT (exact official inference!)
       - CRISP Strict + Mean X_scGPT (old buggy build_paired_fm_lookup)
  2. P0-2 ChemCPA Decoder Mean vs Gaussian Sampling (sciplex3:split2 existing ckpt, 3 draws)
  3. P0-3 PCA Reconstruction-Only Diagnostic (rank = 50, 100, 128, 256, NO drug shift!)
     on neurips:split2, sciplex3:split2, tahoe_plate3:split2
  4. P0-3 CellFlow Direct PCA vs Residual PCA Reconstruction on existing sciplex3:split2 cache
  5. CellDrift (Full) & Reference baselines (No-Change, Naive Additive) on exact same Section-7 metrics.

Outputs saved under `results/fairness_audit/diag_fast_p0/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.utils.extmath import randomized_svd

CELLDRIFT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = CELLDRIFT_ROOT / "scripts" / "baseline"
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(CELLDRIFT_ROOT), str(BASELINE_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift import CellDriftModel, DATASET_PRESETS, load_dataset_and_drugs  # noqa: E402
from celldrift.metrics import CleanDEGAuditor, PerturbationEvaluator  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import (  # noqa: E402
    build_paired_fm_lookup,
    dense_slice,
    get_strict_train_indices,
    resolve_data_paths,
    standardize_drug_embeddings,
)
from audit_metrics import evaluate_fairness_unified, save_audit_result  # noqa: E402

OUT_DIR = CELLDRIFT_ROOT / "results" / "fairness_audit" / "diag_fast_p0"


def load_crisp_ae(ckpt_path: Path, device: str):
    crisp_repo = Path("/home1/lihx/CRISP")
    if str(crisp_repo) not in sys.path:
        sys.path.insert(0, str(crisp_repo))
    from CRISP.model import PertAE

    mo = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd, init_args = mo[0], mo[1]
    ae = PertAE(
        **init_args,
        drug_embeddings=torch.nn.Embedding.from_pretrained(sd["drug_embeddings.weight"]),
        device=device,
    )
    ae.load_state_dict(sd)
    ae = ae.to(device).eval()
    n_params = sum(p.numel() for p in ae.parameters())
    return ae, n_params


def make_crisp_predictor(ae, d2i, device: str, paired_fm_lookup=None, use_mean_fm: bool = False, seed: int = 1327):
    @torch.no_grad()
    def _pred(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        if use_mean_fm and paired_fm_lookup is not None:
            cand = paired_fm_lookup.get(("ood", str(ct)))
            fm_in = cand if (cand is not None and len(cand) == len(X_c)) else np.repeat(FM_c.mean(0, keepdims=True), len(X_c), axis=0)
        else:
            fm_in = FM_c  # Official CRISP per-cell X_scGPT embedding!
        d_id = d2i[str(drug)]
        outs = []
        bs = 512
        # Deterministic per-call RNG for reproducible VAE sampling
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for st in range(0, len(X_c), bs):
            ed = min(st + bs, len(X_c))
            n = ed - st
            preds, _, _, _ = ae.predict(
                genes=torch.from_numpy(X_c[st:ed]).to(device),
                cell_embeddings=torch.from_numpy(fm_in[st:ed]).to(device),
                drugs_idx=torch.full((n,), d_id, dtype=torch.long, device=device),
                dosages=torch.full((n,), float(dose), dtype=torch.float32, device=device),
            )
            outs.append(preds.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    return _pred


def run_pca_recon_only(adata, cfg, split_key: str, ranks, evaluator, auditor, device: str, rows: List[Dict]):
    """Test PCA Reconstruction Only (zero drug shift) across ranks on strict train-only PCA."""
    train_idx, _, _ = get_strict_train_indices(adata, cfg, split_key, strict_ood=True)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    rng = np.random.default_rng(1327)
    fit_idx = rng.choice(train_idx, size=min(40000, len(train_idx)), replace=False) if len(train_idx) > 40000 else train_idx
    X_fit = dense_slice(X_csr, fit_idx)
    x_max = float(X_fit.max())
    pca_mean = X_fit.mean(axis=0).astype(np.float32)
    max_r = min(max(ranks), X_fit.shape[1], len(fit_idx))
    _, _, Vt_all = randomized_svd(X_fit - pca_mean[None, :], n_components=max_r, n_iter=4, random_state=1327)
    Vt_all = Vt_all.astype(np.float32)
    del X_fit

    dev = torch.device(device)
    mu_t = torch.from_numpy(pca_mean).to(dev)
    for r in ranks:
        loadings_t = torch.from_numpy(Vt_all[:r]).to(dev)  # [r, G]

        @torch.no_grad()
        def _pred_pca(X_c, FM_c, drug, dose, ct, L=loadings_t):
            xb = torch.from_numpy(X_c).to(dev)
            z = (xb - mu_t.unsqueeze(0)) @ L.T
            rec = (z @ L + mu_t.unsqueeze(0)).clamp(0.0, x_max)
            return rec.cpu().numpy().astype(np.float32)

        tag = f"PCA Recon-Only (r={r})"
        s, _ = evaluate_fairness_unified(
            adata, cfg, split_key, _pred_pca,
            method_name=tag, seed=1327, strict_ood=True, device=device,
            eval_splits=("ood",), run_clean_deg=True,
            evaluator=evaluator, auditor=auditor,
            extra_meta={"pca_rank": r, "n_params": 0},
        )
        rec = save_audit_result(s, OUT_DIR / f"pca_recon_r{r}_{cfg.name}_{split_key}.json")
        rows.append(rec)
        print(
            f"  [{cfg.name}:{split_key} | {tag:22s}] R2={rec['r2_all']:.4f} R2_de={rec['r2_de50']:.4f} "
            f"SCVar={rec['sc_var']:.3f} Energy={rec['energy_de50']:.3f} Sink={rec['sinkhorn_de50']:.2f} "
            f"CovFrob={rec['cov_frob_err_de']:.3f} CorrMAE={rec['gene_corr_mae_de']:.4f}",
            flush=True,
        )


def main():
    import argparse
    parser=argparse.ArgumentParser(description="Historical v2 diagnostics, excluded from native comparisons")
    parser.add_argument("--legacy",action="store_true",required=True,help="Explicitly run the historical checkpoint comparisons")
    parser.parse_args()
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(1327)
    all_rows: List[Dict] = []

    crisp_repo = Path("/home1/lihx/CRISP")
    if str(crisp_repo) not in sys.path:
        sys.path.insert(0, str(crisp_repo))
    from CRISP.data import drug_to_idx

    datasets_spec = [
        (
            "neurips", "split2",
            CELLDRIFT_ROOT / "results" / "runs" / "celldrift_neurips_split2_s1327.pt",
            CELLDRIFT_ROOT / "results" / "baselines" / "crisp" / "crisp_neurips_split2_s1327.pt",
            crisp_repo / "model_weights" / "nips_split2_model.pt",
            None,
            None,
        ),
        (
            "sciplex3", "split2",
            CELLDRIFT_ROOT / "results" / "runs" / "celldrift_sciplex3_split2_s1327.pt",
            CELLDRIFT_ROOT / "results" / "baselines" / "crisp" / "crisp_sciplex3_split2_s1327.pt",
            crisp_repo / "model_weights" / "sciplex3_split2_model.pt",
            CELLDRIFT_ROOT / "results" / "baselines" / "chemcpa" / "chemcpa_sciplex3_split2_s1327.pt",
            CELLDRIFT_ROOT / "results" / "baselines" / "cellflow" / "_cache" / "cellflow_sciplex3_split2_s1327_pred_pca.npz",
        ),
        (
            "tahoe_plate3", "split2",
            CELLDRIFT_ROOT / "results" / "tahoe_plate3" / "celldrift" / "celldrift_tahoe_plate3_split2_s1327.pt",
            None,
            None,
            None,
            None,
        ),
    ]

    for ds, sp_key, cd_ckpt, crisp_strict_ckpt, crisp_off_ckpt, chemcpa_ckpt, cellflow_cache in datasets_spec:
        print(f"\n{'=' * 84}\n[FAST P0 DIAGNOSTIC] {ds}:{sp_key}\n{'=' * 84}", flush=True)
        cfg = DATASET_PRESETS[ds]
        h5_p, emb_p = resolve_data_paths(ds)
        adata, d2i_cd, drug_emb_raw = load_dataset_and_drugs(
            h5_p, emb_p, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
        )
        evaluator = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=device)
        auditor = CleanDEGAuditor(evaluator)

        # 0. Reference baselines: No-Change Control, Naive Additive, CellDrift (Full)
        tr_deltas = evaluator.train_drug_deltas
        add_key = cfg.additive_key

        for ref_tag, fn in [
            ("No-Change Control", lambda X_c, FM_c, d, ds_, ct: X_c),
            (
                "Naive Additive",
                lambda X_c, FM_c, d, ds_, ct, td=tr_deltas, ak=add_key: (
                    np.maximum(X_c + td[f"{d}_{ds_}" if ak == "drug_dose_name" else d][None, :], 0.0).astype(np.float32)
                    if (f"{d}_{ds_}" if ak == "drug_dose_name" else d) in td
                    else X_c
                ),
            ),
        ]:
            s, _ = evaluate_fairness_unified(
                adata, cfg, sp_key, fn, method_name=ref_tag, seed=1327, strict_ood=True,
                device=device, eval_splits=("ood",), run_clean_deg=True, evaluator=evaluator, auditor=auditor,
                extra_meta={"n_params": 0},
            )
            rec = save_audit_result(s, OUT_DIR / f"ref_{ref_tag.lower().replace(' ', '_')}_{ds}_{sp_key}.json")
            all_rows.append(rec)
            print(
                f"  [{ds}:{sp_key} | {ref_tag:34s}] R2={rec['r2_all']:.4f} R2_de={rec['r2_de50']:.4f} "
                f"MSE_de={rec['mse_de50']:.4f} PrD={rec['pr_delta_de50']:.4f} SCVar={rec['sc_var']:.3f} "
                f"Energy={rec['energy_de50']:.3f} CovFrob={rec['cov_frob_err_de']:.3f} Up25={rec['up25_pr_delta']:.4f}",
                flush=True,
            )

        if cd_ckpt and cd_ckpt.exists():
            cd_model, cd_extra = CellDriftModel.from_checkpoint(str(cd_ckpt), map_location=device)
            cd_model = cd_model.to(device).eval()
            cd_d2i = cd_extra["drug_to_idx"]
            n_p_cd = sum(p.numel() for p in cd_model.parameters() if p.requires_grad)
            s, _ = evaluate_fairness_unified(
                adata, cfg, sp_key,
                lambda X_c, FM_c, d, ds_, ct, m=cd_model, dm=cd_d2i: m.predict_pool(X_c, FM_c, dm[d], ds_, device=torch.device(device), use_flow=True, steps=4),
                method_name="CellDrift (Full)", seed=1327, strict_ood=True,
                device=device, eval_splits=("ood",), run_clean_deg=True, evaluator=evaluator, auditor=auditor,
                extra_meta={"n_params": n_p_cd},
            )
            rec = save_audit_result(s, OUT_DIR / f"celldrift_{ds}_{sp_key}.json")
            all_rows.append(rec)
            print(
                f"  [{ds}:{sp_key} | {'CellDrift (Full)':34s}] R2={rec['r2_all']:.4f} R2_de={rec['r2_de50']:.4f} "
                f"MSE_de={rec['mse_de50']:.4f} PrD={rec['pr_delta_de50']:.4f} SCVar={rec['sc_var']:.3f} "
                f"Energy={rec['energy_de50']:.3f} CovFrob={rec['cov_frob_err_de']:.3f} Up25={rec['up25_pr_delta']:.4f}",
                flush=True,
            )
            del cd_model

        # 1. P0-1: CRISP 3-Way Inference Embedding Audit!
        _, _, d2i_crisp = drug_to_idx(np.array(adata.obs[cfg.perturbation_key].astype(str).values))
        paired_fm_lookup = build_paired_fm_lookup(adata, cfg, sp_key)

        crisp_cases = []
        if crisp_strict_ckpt and crisp_strict_ckpt.exists():
            crisp_cases.append(("CRISP Strict + Mean X_scGPT (Old Bug)", crisp_strict_ckpt, True, True))
            crisp_cases.append(("CRISP Strict + Per-Cell X_scGPT (Fixed)", crisp_strict_ckpt, False, True))
        if crisp_off_ckpt and crisp_off_ckpt.exists():
            crisp_cases.append(("CRISP Official Orig + Per-Cell X_scGPT", crisp_off_ckpt, False, False))

        for label, ckpt_p, use_mean, strict_flag in crisp_cases:
            ae, n_p = load_crisp_ae(ckpt_p, device)
            pred_fn = make_crisp_predictor(ae, d2i_crisp, device, paired_fm_lookup=paired_fm_lookup, use_mean_fm=use_mean)
            s, _ = evaluate_fairness_unified(
                adata, cfg, sp_key, pred_fn, method_name=label, seed=1327, strict_ood=strict_flag,
                device=device, eval_splits=("ood",), run_clean_deg=True, evaluator=evaluator, auditor=auditor,
                extra_meta={"n_params": n_p, "ckpt": str(ckpt_p), "use_mean_fm": use_mean},
            )
            slug = label.lower().replace(" ", "_").replace("+", "").replace("(", "").replace(")", "")
            rec = save_audit_result(s, OUT_DIR / f"{slug}_{ds}_{sp_key}.json")
            all_rows.append(rec)
            print(
                f"  [{ds}:{sp_key} | {label:39s}] R2={rec['r2_all']:.4f} R2_de={rec['r2_de50']:.4f} "
                f"MSE_de={rec['mse_de50']:.4f} PrD={rec['pr_delta_de50']:.4f} SCVar={rec['sc_var']:.3f} "
                f"Energy={rec['energy_de50']:.3f} Sink={rec['sinkhorn_de50']:.2f} "
                f"CovFrob={rec['cov_frob_err_de']:.3f} CorrMAE={rec['gene_corr_mae_de']:.4f} Up25={rec['up25_pr_delta']:.4f}",
                flush=True,
            )
            del ae
            torch.cuda.empty_cache()

        # 2. P0-2: ChemCPA Existing Checkpoint — Decoder Mean vs Gaussian Sampling (3 draws)
        if chemcpa_ckpt and chemcpa_ckpt.exists():
            chemcpa_repo = Path("/home/lihx/concert/baseline/chemCPA")
            if str(chemcpa_repo) not in sys.path:
                sys.path.insert(0, str(chemcpa_repo))
            from chemCPA.model import ComPert

            payload = torch.load(str(chemcpa_ckpt), map_location=device, weights_only=False)
            drug_emb_std = standardize_drug_embeddings(drug_emb_raw).to(device)
            drug_emb_layer = torch.nn.Embedding.from_pretrained(drug_emb_std, freeze=True)
            d2i_cpa = payload["drug_to_idx"]
            cpa_model = ComPert(
                num_genes=adata.shape[1],
                num_drugs=len(d2i_cpa),
                num_covariates=[0],
                device=torch.device(device),
                seed=0,
                doser_type="amortized",
                decoder_activation="ReLU",
                hparams=payload["hparams"],
                drug_embeddings=drug_emb_layer,
                use_drugs_idx=True,
                enable_cpa_mode=False,
            ).to(device)
            cpa_model.load_state_dict(payload["state_dict"])
            cpa_model.eval()
            n_p_cpa = sum(p.numel() for p in cpa_model.parameters() if p.requires_grad)
            x_max = float(adata.X.max())

            def make_cpa_pred(sample_gauss: bool, draw_seed: int):
                @torch.no_grad()
                def _p(X_c, FM_c, drug, dose, ct):
                    d_id = d2i_cpa[str(drug)]
                    dv = 0.0 if str(drug) == cfg.ctrl_drug_name else float(np.log1p(max(float(dose), 0.0)))
                    g = torch.Generator(device=device)
                    g.manual_seed(draw_seed)
                    outs = []
                    for st in range(0, len(X_c), 512):
                        ed = min(st + 512, len(X_c))
                        n = ed - st
                        rec_t, _ = cpa_model.predict(
                            genes=torch.from_numpy(X_c[st:ed]).to(device),
                            drugs_idx=torch.full((n,), d_id, dtype=torch.long, device=device),
                            dosages=torch.full((n,), dv, dtype=torch.float32, device=device),
                            covariates=None,
                        )
                        dim = rec_t.size(1) // 2
                        means = rec_t[:, :dim]
                        if sample_gauss:
                            vars_ = rec_t[:, dim:].clamp(min=1e-4)
                            eps = torch.randn(means.shape, generator=g, device=device, dtype=means.dtype)
                            pred = means + eps * vars_.sqrt()
                        else:
                            pred = means
                        outs.append(pred.clamp(0.0, x_max).cpu().numpy())
                    return np.concatenate(outs, axis=0).astype(np.float32)
                return _p

            for lbl, sg, dseed in [
                ("ChemCPA (Old Ckpt, Decoder Mean)", False, 1327),
                ("ChemCPA (Old Ckpt, Gauss Sample s1)", True, 1327),
                ("ChemCPA (Old Ckpt, Gauss Sample s2)", True, 42),
                ("ChemCPA (Old Ckpt, Gauss Sample s3)", True, 2025),
            ]:
                s, _ = evaluate_fairness_unified(
                    adata, cfg, sp_key, make_cpa_pred(sg, dseed),
                    method_name=lbl, seed=dseed, strict_ood=True, device=device,
                    eval_splits=("ood",), run_clean_deg=True, evaluator=evaluator, auditor=auditor,
                    extra_meta={"n_params": n_p_cpa, "sample_gaussian": sg},
                )
                slug = lbl.lower().replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")
                rec = save_audit_result(s, OUT_DIR / f"{slug}_{ds}_{sp_key}.json")
                all_rows.append(rec)
                print(
                    f"  [{ds}:{sp_key} | {lbl:39s}] R2={rec['r2_all']:.4f} R2_de={rec['r2_de50']:.4f} "
                    f"MSE_de={rec['mse_de50']:.4f} PrD={rec['pr_delta_de50']:.4f} SCVar={rec['sc_var']:.3f} "
                    f"Energy={rec['energy_de50']:.3f} Sink={rec['sinkhorn_de50']:.2f} "
                    f"CovFrob={rec['cov_frob_err_de']:.3f} CorrMAE={rec['gene_corr_mae_de']:.4f} Up25={rec['up25_pr_delta']:.4f}",
                    flush=True,
                )
            del cpa_model
            torch.cuda.empty_cache()

        # 3. P0-3: CellFlow Existing Cache — Direct PCA vs Residual PCA Reconstruction!
        if cellflow_cache and cellflow_cache.exists():
            cache = np.load(str(cellflow_cache), allow_pickle=True)
            pca_mean_cf = np.asarray(cache["pca_mean"], dtype=np.float32)
            pca_load_cf = np.asarray(cache["pca_loadings"], dtype=np.float32)
            clip_min_cf = float(cache["clip_min"].item()) if "clip_min" in cache else 0.0
            clip_max_cf = float(cache["clip_max"].item()) if "clip_max" in cache else 1e6
            recs = json.loads(str(cache["index_json"].item()))
            key_map = {(str(r["split"]), str(r["cell_type"]), str(r["drug"]), round(float(r["dose"]), 8)): str(r["array_key"]) for r in recs}

            dev = torch.device(device)
            mu_cf_t = torch.from_numpy(pca_mean_cf).to(dev)
            L_cf_t = torch.from_numpy(pca_load_cf).to(dev)  # [K, G]

            for lbl, is_res in [
                ("CellFlow (Official Direct PCA Recon)", False),
                ("CellFlow (+Residual PCA Recon)", True),
            ]:
                @torch.no_grad()
                def _pred_cf(X_c, FM_c, drug, dose, ct, res=is_res):
                    ak = key_map[("ood", str(ct), str(drug), round(float(dose), 8))]
                    z_pred = torch.from_numpy(np.asarray(cache[ak], dtype=np.float32)).to(dev)
                    if res:
                        xb = torch.from_numpy(X_c).to(dev)
                        z_ctrl = (xb - mu_cf_t.unsqueeze(0)) @ L_cf_t.T
                        out = (xb + (z_pred - z_ctrl) @ L_cf_t).clamp(clip_min_cf, clip_max_cf)
                    else:
                        out = (z_pred @ L_cf_t + mu_cf_t.unsqueeze(0)).clamp(clip_min_cf, clip_max_cf)
                    return out.cpu().numpy().astype(np.float32)

                s, _ = evaluate_fairness_unified(
                    adata, cfg, sp_key, _pred_cf, method_name=lbl, seed=1327, strict_ood=True,
                    device=device, eval_splits=("ood",), run_clean_deg=True, evaluator=evaluator, auditor=auditor,
                    extra_meta={"residual_recon": is_res, "n_pcs": int(pca_load_cf.shape[0])},
                )
                slug = lbl.lower().replace(" ", "_").replace("+", "").replace("(", "").replace(")", "")
                rec = save_audit_result(s, OUT_DIR / f"{slug}_{ds}_{sp_key}.json")
                all_rows.append(rec)
                print(
                    f"  [{ds}:{sp_key} | {lbl:39s}] R2={rec['r2_all']:.4f} R2_de={rec['r2_de50']:.4f} "
                    f"MSE_de={rec['mse_de50']:.4f} PrD={rec['pr_delta_de50']:.4f} SCVar={rec['sc_var']:.3f} "
                    f"Energy={rec['energy_de50']:.3f} Sink={rec['sinkhorn_de50']:.2f} "
                    f"CovFrob={rec['cov_frob_err_de']:.3f} CorrMAE={rec['gene_corr_mae_de']:.4f} Up25={rec['up25_pr_delta']:.4f}",
                    flush=True,
                )

        # 4. P0-3: PCA Reconstruction-Only Diagnostic (ranks = 50, 100, 128, 256)
        run_pca_recon_only(adata, cfg, sp_key, [50, 100, 128, 256], evaluator, auditor, device, all_rows)

    df_all = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "diag_fast_p0_summary.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"\n=== SAVED FAST P0 DIAGNOSTIC SUMMARY -> {out_csv} ===", flush=True)
    cols = ["dataset", "split", "method", "r2_all", "r2_de50", "mse_de50", "pr_delta_de50", "sc_var", "energy_de50", "cov_frob_err_de", "gene_corr_mae_de", "up25_pr_delta"]
    print(df_all[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

