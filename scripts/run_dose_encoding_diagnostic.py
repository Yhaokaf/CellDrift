#!/usr/bin/env python3
"""Diagnostic ablation on SciPlex3 4-dose response curves (10nM -> 100nM -> 1uM -> 10uM).

Root-cause diagnosis of flat within-drug dose curves in default CellDrift:
  1. `LayerNorm` at the entry of `shared_head` and `spec_head` is scale-invariant to
     multiplying `h_d_raw` by a positive scalar `s = doser(h_d_raw, dose)`, attenuating
     scalar dose modulation to only bias-ratio residuals (~0.1%).
  2. `log1p(dose)` compresses `[0.001, 0.01, 0.1]` linearly instead of in log-molar decades.

This isolated diagnostic evaluates `PostNormLogDoseCellDrift` (0 extra parameters: moves
the scalar `doser` gate *after* `shared_head`/`spec_head` and uses log-molar encoding
`log10(dose + 1e-4) + 4.0`) across all 3 SciPlex3 strict zero-shot splits, without altering
the core `celldrift/model.py` benchmark code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/home1/lihx/CellDrift")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from celldrift import (
    DATASET_PRESETS,
    CellDriftModel,
    CellDriftTrainer,
    PerturbationEvaluator,
    StrictZeroShotSampler,
    TrainConfig,
    compute_manifold_centroids,
    fit_train_pca,
    load_dataset_and_drugs,
)
from celldrift.utils import set_seed

OUT_DIR = ROOT / "results" / "icml_analyses"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 0.0
    pr = float(pearsonr(a, b)[0])
    sp_v = float(spearmanr(a, b)[0])
    return (0.0 if np.isnan(pr) else pr), (0.0 if np.isnan(sp_v) else sp_v)


class PostNormLogDoseCellDrift(CellDriftModel):
    """Exact same parameters as CellDriftModel, applying log-molar scalar dosing post-LayerNorm."""

    def encode_drug_and_dose(
        self, drug_idx: torch.Tensor, dose: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u_d = self.rdkit_table[drug_idx]
        h_rdkit = self.rdkit_encoder(u_d)
        h_id = self.drug_id_emb(drug_idx)
        if self.training:
            keep = (torch.rand(drug_idx.shape[0], 1, device=drug_idx.device) > 0.15).float()
            h_d_raw = h_rdkit + keep * h_id
        else:
            h_d_raw = h_rdkit + h_id

        # Log-molar decade encoding: 0 -> 0.0, 10nM (0.001) -> 1.04, 100nM -> 2.00, 1uM -> 3.00, 10uM -> 4.00
        dose_feat = torch.log10(dose.unsqueeze(-1).clamp(min=0.0) + 1e-4) + 4.0
        dose_scale = self.doser(torch.cat([h_d_raw, dose_feat], dim=-1))
        return h_d_raw, dose_scale

    def encode(
        self,
        e0: torch.Tensor,
        drug_idx: torch.Tensor,
        dose: torch.Tensor,
        is_ctrl: Optional[torch.Tensor] = None,
        stage1_shared_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e0_norm = F.normalize(e0, p=2, dim=-1)
        if self.training and self.context_noise_std > 0:
            e0_in = F.normalize(e0_norm + torch.randn_like(e0_norm) * self.context_noise_std, p=2, dim=-1)
        else:
            e0_in = e0_norm

        h_d_raw, dose_scale = self.encode_drug_and_dose(drug_idx, dose)
        if is_ctrl is not None:
            tm = (1.0 - is_ctrl.float()).unsqueeze(-1)
            h_d_raw = h_d_raw * tm
            dose_scale = dose_scale * tm

        # Apply dose_scale AFTER LayerNorm-headed MLP so LayerNorm cannot cancel scalar magnitude!
        delta_shared = dose_scale * self.shared_head(h_d_raw)
        if is_ctrl is not None:
            delta_shared = delta_shared * (1.0 - is_ctrl.float()).unsqueeze(-1)

        if stage1_shared_only:
            return delta_shared, h_d_raw * dose_scale, torch.zeros((e0.shape[0], 1), device=e0.device, dtype=e0.dtype)

        h_c = self.fm_encoder(e0_in)
        alpha = self.compute_manifold_alpha(e0_norm)

        gamma, beta = self.cell_to_film(h_c).chunk(2, dim=-1)
        h_int = (1.0 + alpha * 0.5 * torch.tanh(gamma)) * h_d_raw + alpha * 0.5 * torch.tanh(beta)

        delta_spec = dose_scale * alpha * self.spec_head(h_int)
        delta = delta_shared + delta_spec
        h_flow_cond = h_int * dose_scale
        if is_ctrl is not None:
            tm = (1.0 - is_ctrl.float()).unsqueeze(-1)
            delta = delta * tm
            h_flow_cond = h_flow_cond * tm

        return delta, h_flow_cond, alpha


def eval_4dose_curves(model, adata, d2i, cfg, sp_key: str, ct: str, device: torch.device) -> Dict[str, float]:
    obs = adata.obs
    sp_v = obs[sp_key].astype(str).values
    ct_v = obs[cfg.celltype_key].astype(str).values
    ctrl_v = obs[cfg.control_key].values == 1
    cond_v = obs[cfg.perturbation_key].astype(str).values
    dose_v = obs[cfg.dose_key].astype(float).values
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    fm_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)

    doses_sorted = [0.001, 0.01, 0.1, 1.0]
    dose_labels = ["10nM", "100nM", "1uM", "10uM"]

    c_idx = np.flatnonzero((sp_v == "ood") & ctrl_v & (ct_v == ct))
    rng = np.random.default_rng(1327)
    c_sub = rng.choice(c_idx, size=1000, replace=False) if len(c_idx) > 1000 else c_idx
    Xc = X_csr[c_sub].toarray().astype(np.float32) if sp.issparse(X_csr) else X_csr[c_sub].astype(np.float32)
    FMc = fm_all[c_sub]
    mu_c_full = np.asarray(X_csr[c_idx].mean(axis=0)).ravel().astype(np.float32)
    mu_c_sub = Xc.mean(axis=0)

    t_ct = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == ct))
    drugs_all = sorted(np.unique(cond_v[t_ct]))

    gt_mat, pr_mat = {}, {}
    for drug in drugs_all:
        if drug not in d2i:
            continue
        d_mask = t_ct[cond_v[t_ct] == drug]
        gt_4 = []
        valid_4 = True
        for dv in doses_sorted:
            sub = d_mask[np.isclose(dose_v[d_mask], dv)]
            if len(sub) < 3:
                valid_4 = False
                break
            mu_t = np.asarray(X_csr[sub].mean(axis=0)).ravel().astype(np.float32)
            gt_4.append(float(np.linalg.norm(mu_t - mu_c_full)))
        if not valid_4:
            continue
        gt_mat[drug] = np.array(gt_4, dtype=np.float64)
        pr_4 = []
        for dv in doses_sorted:
            Yp = model.predict_pool(Xc, FMc, d2i[drug], dv, device=device, use_flow=True, steps=4)
            pr_4.append(float(np.linalg.norm(Yp.mean(axis=0) - mu_c_sub)))
        pr_mat[drug] = np.array(pr_4, dtype=np.float64)

    drug_list = sorted(gt_mat.keys())
    top30 = sorted(drug_list, key=lambda d: -gt_mat[d][-1])[:30]
    c_prs, c_sps, mono_hits = [], [], []
    for d in top30:
        pr, sp_c = safe_corr(gt_mat[d], pr_mat[d])
        c_prs.append(pr)
        c_sps.append(sp_c)
        mono_hits.append(float(pr_mat[d][-1] > pr_mat[d][0]))

    flat_gt = np.concatenate([gt_mat[d] for d in drug_list])
    flat_pr = np.concatenate([pr_mat[d] for d in drug_list])
    flat_pcc, flat_sp = safe_corr(flat_gt, flat_pr)
    _, rank_10uM = safe_corr(
        np.array([gt_mat[d][-1] for d in drug_list]),
        np.array([pr_mat[d][-1] for d in drug_list]),
    )
    curve_norms = [float(np.mean([pr_mat[d][i] for d in top30])) for i in range(4)]
    gt_norms = [float(np.mean([gt_mat[d][i] for d in top30])) for i in range(4)]

    return {
        "n_drugs_4dose": len(drug_list),
        "top30_curve_pcc": float(np.mean(c_prs)),
        "top30_curve_sp": float(np.mean(c_sps)),
        "top30_mono_rate": float(np.mean(mono_hits)),
        "global_748_pcc": flat_pcc,
        "global_748_sp": flat_sp,
        "rank_sp_10uM": rank_10uM,
        "pred_norm_10nM": curve_norms[0],
        "pred_norm_100nM": curve_norms[1],
        "pred_norm_1uM": curve_norms[2],
        "pred_norm_10uM": curve_norms[3],
        "gt_norm_10nM": gt_norms[0],
        "gt_norm_100nM": gt_norms[1],
        "gt_norm_1uM": gt_norms[2],
        "gt_norm_10uM": gt_norms[3],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DATASET_PRESETS["sciplex3"]
    data_dir = Path("/home1/lihx/CRISP/data")
    adata, d2i, drug_emb = load_dataset_and_drugs(
        str(data_dir / "downloaded" / cfg.default_h5ad),
        str(data_dir / "drug_embeddings" / cfg.default_drug_emb),
        perturbation_key=cfg.perturbation_key,
        smiles_key=cfg.smiles_key,
    )

    rows = []
    for sp_key, ct in (("split", "A549"), ("split2", "K562"), ("split3", "MCF7")):
        set_seed(1327)
        sampler = StrictZeroShotSampler(adata, d2i, cfg, split_key=sp_key, strict_ood=True, seed=1327)
        centroids = compute_manifold_centroids(adata, cfg=cfg, split_key=sp_key, strict_ood=True)
        pca_basis = fit_train_pca(adata, cfg=cfg, split_key=sp_key, rank=128, strict_ood=True, seed=1327)
        model = PostNormLogDoseCellDrift(
            num_genes=adata.shape[1],
            num_drugs=len(d2i),
            drug_emb_matrix=drug_emb,
            train_centroids=centroids,
            pca_basis=pca_basis,
            fm_dim=adata.obsm[cfg.fm_key].shape[1],
        ).to(device)
        trainer = CellDriftTrainer(model, TrainConfig(), device=device)
        info = trainer.fit(sampler, run_label=f"PostNormLogDose_sciplex3_{sp_key}")

        ev = PerturbationEvaluator(adata, cfg=cfg, split_key=sp_key, device=str(device))

        @torch.no_grad()
        def pred_fn(X_c, FM_c, drug, dose, ct_):
            return model.predict_pool(X_c, FM_c, d2i[drug], dose, device=device, use_flow=True, steps=4)

        eval_sum, _ = ev.evaluate(pred_fn, splits=("ood",))
        ood_res = eval_sum["ood"]
        dose_res = eval_4dose_curves(model, adata, d2i, cfg, sp_key, ct, device)

        rec = {
            "split": sp_key,
            "cell_type": ct,
            "method": "CellDrift (+PostNorm Log-Molar Dose)",
            "n_params": info["n_params"],
            "train_sec": info["train_elapsed_sec"],
            "r2score": ood_res["r2score"],
            "r2score_de": ood_res["r2score_de"],
            "r2score_de100": ood_res["r2score_de100"],
            "mse_de": ood_res["mse_de"],
            "pearson_delta_de": ood_res["pearson_delta_de"],
            "spearman_delta_de": ood_res["spearman_delta_de"],
            "energy_de": ood_res["energy_de"],
            "sc_var": ood_res["var_ratio_all_med"],
            **dose_res,
        }
        rows.append(rec)
        print(
            f"\n[DIAG | {ct:4s}] R2_de={rec['r2score_de']:.4f} MSE_de={rec['mse_de']:.4f} "
            f"PrD_de={rec['pearson_delta_de']:.4f} Energy={rec['energy_de']:.3f} | "
            f"Top30CurvePCC={rec['top30_curve_pcc']:.3f} Sp={rec['top30_curve_sp']:.3f} "
            f"Mono={rec['top30_mono_rate']:.2f} Global748_PCC={rec['global_748_pcc']:.3f} "
            f"Norms=[{rec['pred_norm_10nM']:.2f}, {rec['pred_norm_100nM']:.2f}, "
            f"{rec['pred_norm_1uM']:.2f}, {rec['pred_norm_10uM']:.2f}]",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "sciplex3_postnorm_logdose_diagnostic.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}", flush=True)
    print(df[["cell_type", "r2score_de", "mse_de", "pearson_delta_de", "energy_de", "top30_curve_pcc", "top30_mono_rate", "global_748_pcc", "rank_sp_10uM"]].to_string(index=False))


if __name__ == "__main__":
    main()
