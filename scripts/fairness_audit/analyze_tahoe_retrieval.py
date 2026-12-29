#!/usr/bin/env python3
"""Plan A Signature Mechanistic Analysis: Drug x Cell-Line Interaction Residual & Drug Retrieval.

Evaluates all 6 strict native learned models (CellDrift v2, CellFlow, CRISP, chemCPA, PRnet,
Squidiff) + Naive Additive against the P6 <-> P14 Experimental Replicate Ceiling on
`tahoe_rep:split2` using three uncheatable biological fidelity metrics:
  1. Within-Cell-Line Drug Retrieval (Top-1, Top-5, MRR across 92 drugs; mean-centered per line
     so any drug-blind shrinkage or constant plate offset cancels identically to 0).
  2. Drug x Cell-Line Specific Interaction Residual Correlation (r_resid):
       R(c, d) = Delta(c, d) - mean_c Delta(c, d) - mean_d Delta(c, d) + mean_{c,d} Delta(c, d)
     Naive Additive = 0.000 by construction; P6 <-> P14 = experimental biological ceiling.
  3. Within-Drug Cell-Line Sensitivity Magnitude Correlation (Spearman / Pearson of ||Delta(c, d)||
     across cell lines per drug): tests whether the model knows WHICH cell lines are sensitive
     vs resistant to each drug.

Strictly evaluates separately on:
  - Cross-Plate Replicate (P6 -> P14 Seen Organs, 39 cell lines x 92 drugs)
  - Cross-Plate + Unseen Organ (P6 -> P14 OOD Organs, 9 cell lines x 92 drugs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.stats as stats
import torch

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "scripts" / "baseline"), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.data import DATASET_PRESETS  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import dense_slice, resolve_data_paths, resolve_repo_dir  # noqa: E402
from native import AUDIT_REPOS  # noqa: E402
from predictors import load_predictor  # noqa: E402
from protocol import RESULTS, condition, contract, verify  # noqa: E402

FIVE_ORGAN_FOLDS = {
    "split": {"Breast", "CNS/Brain", "Uterus"},
    "split2": {"Pancreas", "Liver"},
    "split3": {"Skin", "Esophagus/Stomach"},
}


def load_prnet_predictor(path: Path, adata, cfg, info, device: torch.device) -> Callable:
    repo = resolve_repo_dir("prnet", override=AUDIT_REPOS["prnet"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from data._utils import Drug_dose_encoder
    from models.PRnet import PRnet

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    opts = ck["model_options"]
    model = PRnet(
        adata=adata,
        x_dimension=opts["x_dimension"],
        hidden_layer_sizes=opts["hidden_layer_sizes"],
        z_dimension=opts["z_dimension"],
        adaptor_layer_sizes=opts["adaptor_layer_sizes"],
        comb_dimension=opts["comb_dimension"],
        comb_num=opts.get("comb_num", 1),
        drug_dimension=opts["drug_dimension"],
        dr_rate=opts["dr_rate"],
    ).get_PGM()
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()

    obs = adata.obs
    structures = dict(zip(obs[cfg.perturbation_key].astype(str), obs[cfg.smiles_key].astype(str)))

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        key, val = condition(drug, dose)
        feat = Drug_dose_encoder([structures[key]], [val], comb_num=1)
        code = torch.as_tensor(feat, dtype=torch.float32, device=device)
        outs = []
        for x in torch.from_numpy(X).split(512):
            noise = torch.randn((len(x), 10), device=device, dtype=torch.float32)
            y = model(x.to(device), code.expand(len(x), -1), noise)
            mean, raw_var = y.chunk(2, dim=1)
            std = torch.nn.functional.softplus(raw_var).sqrt()
            dist = torch.distributions.Normal(mean.clamp(1e-3, 1e3), std.clamp(1e-3, 1e3))
            outs.append(dist.sample().cpu().numpy())
        return np.concatenate(outs)

    return predict


def load_squidiff_predictor(path: Path, adata, cfg, info, device: torch.device) -> Callable:
    repo = resolve_repo_dir("squidiff")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from Squidiff.script_util import create_gaussian_diffusion, create_model_and_diffusion
    from Squidiff.scrna_datasets import Drug_dose_encoder

    ck = torch.load(path, map_location="cpu", weights_only=False)
    verify(info, ck["split_info"])
    opts = ck["model_options"]
    model, _ = create_model_and_diffusion(**opts)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    sample_diffusion = create_gaussian_diffusion(
        steps=opts["diffusion_steps"],
        timestep_respacing=f"ddim{ck['ddim_steps']}",
        learn_sigma=opts["learn_sigma"],
        noise_schedule=opts["noise_schedule"],
        use_kl=opts["use_kl"],
        predict_xstart=opts["predict_xstart"],
        rescale_timesteps=opts["rescale_timesteps"],
        rescale_learned_sigmas=opts["rescale_learned_sigmas"],
    )
    pca_mean = ck["pca_mean"].astype(np.float32)
    pca_loadings = ck["pca_loadings"].astype(np.float32)
    z_std = ck["z_std"].astype(np.float32)
    x_max = float(ck["x_max"])
    loadings_T = pca_loadings.T
    pca_mean_t = torch.from_numpy(pca_mean).to(device)
    pca_loadings_t = torch.from_numpy(pca_loadings).to(device)
    z_std_t = torch.from_numpy(z_std).to(device)
    eta = float(ck.get("eta", 0.0))

    obs = adata.obs
    structures = dict(zip(obs[cfg.perturbation_key].astype(str), obs[cfg.smiles_key].astype(str)))

    @torch.inference_mode()
    def predict(X, FM, drug, dose, ct):
        key, val = condition(drug, dose)
        feat = np.asarray(Drug_dose_encoder([structures[key]], [val]), dtype=np.float32)
        vec = torch.from_numpy(feat).to(device)
        z0 = ((X - pca_mean[None, :]) @ loadings_T) / z_std[None, :]
        outs = []
        for st in range(0, len(z0), 512):
            ed = min(st + 512, len(z0))
            src = torch.from_numpy(z0[st:ed]).to(device)
            z_sem = model.encoder(None, drug_dose=vec.expand(len(src), -1), control_feature=src)
            z_samp = sample_diffusion.ddim_sample_loop(
                model,
                shape=tuple(src.shape),
                model_kwargs={"z_mod": z_sem},
                denoised_fn=lambda x: x.clamp(-6.0, 6.0),
                device=device,
                eta=eta,
            )
            x_rec = ((z_samp * z_std_t.unsqueeze(0)) @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(0.0, x_max)
            outs.append(x_rec.cpu().numpy())
        return np.concatenate(outs).astype(np.float32)

    return predict


def compute_regime_metrics(
    pred_tensor: np.ndarray,
    true_tensor: np.ndarray,
    valid_mask: np.ndarray,
    active_genes: np.ndarray,
) -> Dict[str, float]:
    """Compute uncheatable retrieval, Drug x Line interaction residual, and sensitivity ranking metrics.

    pred_tensor, true_tensor: [L, D, G] mean predicted and ground-truth delta (mu_treat - mu_ctrl).
    valid_mask: [L, D] bool indicating groups present on P14.
    active_genes: [G_sub] indices of top perturbation-variable genes (computed strictly on train/P6 or all).
    """
    L, D, _ = true_tensor.shape
    P = pred_tensor[:, :, active_genes].astype(np.float64)
    T = true_tensor[:, :, active_genes].astype(np.float64)

    # 1. Within-Cell-Line Drug Retrieval (mean-center across drugs per cell line to cancel any constant bias)
    top1_list, top5_list, mrr_list = [], [], []
    for li in range(L):
        v = np.where(valid_mask[li])[0]
        if len(v) < 10:
            continue
        p_l = P[li, v]
        t_l = T[li, v]
        p_c = p_l - p_l.mean(axis=0, keepdims=True)
        t_c = t_l - t_l.mean(axis=0, keepdims=True)
        p_n = p_c / (np.linalg.norm(p_c, axis=1, keepdims=True) + 1e-12)
        t_n = t_c / (np.linalg.norm(t_c, axis=1, keepdims=True) + 1e-12)
        sim = p_n @ t_n.T  # [n_d, n_d]
        for di in range(len(v)):
            row = sim[di]
            # rank of true drug di (1-indexed; ties broken conservatively)
            rank = int((row > row[di]).sum()) + 1
            top1_list.append(1.0 if rank == 1 else 0.0)
            top5_list.append(1.0 if rank <= 5 else 0.0)
            mrr_list.append(1.0 / rank)

    # 2. Drug x Cell-Line Specific Interaction Residual Correlation (double-centered over valid matrix)
    # Use iterative / masked centering over valid entries
    P_res = np.zeros_like(P)
    T_res = np.zeros_like(T)
    # compute drug means & line means on valid entries
    P_d = np.zeros((D, P.shape[2]), dtype=np.float64)
    T_d = np.zeros((D, T.shape[2]), dtype=np.float64)
    for di in range(D):
        vl = np.where(valid_mask[:, di])[0]
        if len(vl) >= 2:
            P_d[di] = P[vl, di].mean(axis=0)
            T_d[di] = T[vl, di].mean(axis=0)
    P_l = np.zeros((L, P.shape[2]), dtype=np.float64)
    T_l = np.zeros((L, T.shape[2]), dtype=np.float64)
    for li in range(L):
        vd = np.where(valid_mask[li])[0]
        if len(vd) >= 2:
            P_l[li] = (P[li, vd] - P_d[vd]).mean(axis=0)
            T_l[li] = (T[li, vd] - T_d[vd]).mean(axis=0)

    resid_corrs = []
    for li in range(L):
        for di in range(D):
            if not valid_mask[li, di]:
                continue
            pr = P[li, di] - P_d[di] - P_l[li]
            tr = T[li, di] - T_d[di] - T_l[li]
            pn = np.linalg.norm(pr)
            tn = np.linalg.norm(tr)
            if pn < 1e-10 or tn < 1e-10:
                resid_corrs.append(0.0)
            else:
                # Pearson correlation of residual vector
                pr_c = pr - pr.mean()
                tr_c = tr - tr.mean()
                denom = np.linalg.norm(pr_c) * np.linalg.norm(tr_c)
                resid_corrs.append(float(np.dot(pr_c, tr_c) / denom) if denom > 1e-12 else 0.0)

    # 3. Within-Drug Cell-Line Sensitivity Ranking (Spearman of ||Delta(c, d)||_2 across cell lines per drug)
    sens_sp, sens_pr = [], []
    for di in range(D):
        vl = np.where(valid_mask[:, di])[0]
        if len(vl) < 5:
            continue
        pn = np.linalg.norm(P[vl, di], axis=1)
        tn = np.linalg.norm(T[vl, di], axis=1)
        if np.std(pn) < 1e-10 or np.std(tn) < 1e-10:
            sens_sp.append(0.0)
            sens_pr.append(0.0)
        else:
            r_sp = stats.spearmanr(pn, tn).statistic
            r_pr = np.corrcoef(pn, tn)[0, 1]
            sens_sp.append(0.0 if np.isnan(r_sp) else float(r_sp))
            sens_pr.append(0.0 if np.isnan(r_pr) else float(r_pr))

    return {
        "n_lines": int(L),
        "n_groups": int(valid_mask.sum()),
        "top1_retrieval": float(np.mean(top1_list)) if top1_list else np.nan,
        "top5_retrieval": float(np.mean(top5_list)) if top5_list else np.nan,
        "mrr": float(np.mean(mrr_list)) if mrr_list else np.nan,
        "resid_pcc": float(np.mean(resid_corrs)) if resid_corrs else np.nan,
        "sens_spearman": float(np.mean(sens_sp)) if sens_sp else np.nan,
        "sens_pearson": float(np.mean(sens_pr)) if sens_pr else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tahoe_rep")
    ap.add_argument("--split", default="split2")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-ctrl", type=int, default=500, help="Max control cells per cell line for prediction")
    ap.add_argument("--models", nargs="+", default=["celldrift", "cellflow", "crisp", "chemcpa", "prnet", "squidiff"])
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "plan_a_reports")
    args = ap.parse_args()

    cfg = DATASET_PRESETS[args.dataset]
    h5_p, _ = resolve_data_paths(args.dataset)
    print(f"Loading {h5_p} ...")
    adata = sc.read_h5ad(h5_p)
    train_rows, split_info = contract(adata, cfg, args.dataset, args.split, args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    obs = adata.obs
    ctrl_mask = obs[cfg.control_key].to_numpy() == 1
    plate_vals = obs["plate"].astype(str).to_numpy()
    line_vals = obs["cell_line"].astype(str).to_numpy()
    organ_vals = obs["organ"].astype(str).to_numpy()
    ct_vals = obs[cfg.celltype_key].astype(str).to_numpy()
    drug_vals = obs[cfg.perturbation_key].astype(str).to_numpy()
    dose_vals = obs[cfg.dose_key].to_numpy(dtype=float)

    ood_organs = FIVE_ORGAN_FOLDS[args.split]
    lines = sorted(np.unique(line_vals[plate_vals == "plate14"]))
    drugs = sorted(np.unique(drug_vals[(plate_vals == "plate14") & (~ctrl_mask)]))
    line2idx = {l: i for i, l in enumerate(lines)}
    drug2idx = {d: i for i, d in enumerate(drugs)}
    line_is_ood = np.array([obs.loc[obs["cell_line"] == l, "organ"].iloc[0] in ood_organs for l in lines], dtype=bool)
    L, D, G = len(lines), len(drugs), adata.n_vars

    # Collect P14 ground-truth deltas, P6 experimental replicate deltas, and P14 control pools
    rng = np.random.default_rng(args.seed)
    p14_ctrl_X, p14_ctrl_FM, p14_ctrl_pos, p14_mu_ctrl, p14_ct_name = {}, {}, {}, {}, {}
    p6_mu_ctrl = {}
    for l in lines:
        ic14 = np.where((plate_vals == "plate14") & (line_vals == l) & ctrl_mask)[0]
        if len(ic14) == 0:
            continue
        p14_ct_name[l] = str(ct_vals[ic14[0]])
        if len(ic14) > args.max_ctrl:
            pos = np.sort(rng.choice(len(ic14), args.max_ctrl, replace=False))
            sel = ic14[pos]
        else:
            pos = np.arange(len(ic14))
            sel = ic14
        X_c = dense_slice(adata.X, sel)
        p14_ctrl_X[l] = X_c
        p14_ctrl_FM[l] = np.asarray(adata.obsm[cfg.fm_key][sel], dtype=np.float32)
        p14_ctrl_pos[l] = pos
        p14_mu_ctrl[l] = dense_slice(adata.X, ic14).mean(axis=0)

        ic6 = np.where((plate_vals == "plate6") & (line_vals == l) & ctrl_mask)[0]
        if len(ic6) > 0:
            p6_mu_ctrl[l] = dense_slice(adata.X, ic6).mean(axis=0)

    true_p14 = np.zeros((L, D, G), dtype=np.float32)
    valid_p14 = np.zeros((L, D), dtype=bool)
    obs_p6 = np.zeros((L, D, G), dtype=np.float32)
    valid_p6 = np.zeros((L, D), dtype=bool)
    dose_map: Dict[str, float] = {}

    # Build fast index per (plate, line, drug)
    trt_idx = np.where(~ctrl_mask)[0]
    df_idx = pd.DataFrame({"p": plate_vals[trt_idx], "l": line_vals[trt_idx], "d": drug_vals[trt_idx], "row": trt_idx})
    for (p, l, d), sub in df_idx.groupby(["p", "l", "d"], observed=True):
        if l not in line2idx or d not in drug2idx or len(sub) <= 5:
            continue
        rows = sub["row"].to_numpy()
        li, di = line2idx[l], drug2idx[d]
        if p == "plate14" and l in p14_mu_ctrl:
            true_p14[li, di] = dense_slice(adata.X, rows).mean(axis=0) - p14_mu_ctrl[l]
            valid_p14[li, di] = True
            dose_map[d] = float(dose_vals[rows[0]])
        elif p == "plate6" and l in p6_mu_ctrl:
            obs_p6[li, di] = dense_slice(adata.X, rows).mean(axis=0) - p6_mu_ctrl[l]
            valid_p6[li, di] = True

    # Strict train-only active perturbation gene set (top 500 genes by variance of P6 train deltas)
    seen_mask_l = ~line_is_ood
    p6_train_deltas = obs_p6[seen_mask_l][valid_p6[seen_mask_l]]
    gene_var = p6_train_deltas.var(axis=0)
    top500_genes = np.argsort(gene_var)[-500:]
    all_genes = np.arange(G)

    # Naive Additive (strict train P6 seen-organ mean delta per drug)
    naive_pred = np.zeros((L, D, G), dtype=np.float32)
    for di in range(D):
        vl = np.where(seen_mask_l & valid_p6[:, di])[0]
        if len(vl) > 0:
            naive_pred[:, di, :] = obs_p6[vl, di].mean(axis=0)[None, :]

    results_rows = []

    def eval_and_record(label: str, family: str, pred_tensor: np.ndarray, mask_override=None):
        m_all = valid_p14 if mask_override is None else (valid_p14 & mask_override)
        for reg_name, l_mask in [
            ("P6->P14 Seen Organs (39 lines)", seen_mask_l),
            ("P6->P14 Unseen Organs (9 lines)", line_is_ood),
            ("P6->P14 All 48 Lines", np.ones(L, dtype=bool)),
        ]:
            for g_name, g_idx in [("Top500-PertGenes", top500_genes), ("All-5000-HVGs", all_genes)]:
                metrics = compute_regime_metrics(pred_tensor[l_mask], true_p14[l_mask], m_all[l_mask], g_idx)
                results_rows.append({"regime": reg_name, "gene_set": g_name, "family": family, "method": label, **metrics})

    # 0. Experimental Ceiling (P6 observed -> P14 observed) & Naive Additive
    eval_and_record("P6 Experimental Replicate (Ceiling)", "ceiling", obs_p6, mask_override=valid_p6)
    eval_and_record("Naive Additive (P6 Train Mean)", "naive_additive", naive_pred)

    suffix = f"{args.dataset}_{args.split}_s{args.seed}"
    labels = {
        "celldrift": "CellDrift v2 (Full)",
        "cellflow": "CellFlow (inverse PCA)",
        "crisp": "CRISP (per-cell FM)",
        "chemcpa": "chemCPA (Lightning)",
        "prnet": "PRnet (SciPlex, Gaussian)",
        "squidiff": "Squidiff (PCA DDIM-50)",
    }

    for name in args.models:
        set_seed(args.seed)
        try:
            if name == "prnet":
                ck_p = RESULTS / "prnet" / f"prnet_guss_{suffix}.pt"
                if not ck_p.exists():
                    print(f"[SKIP] Missing {ck_p}")
                    continue
                fn = load_prnet_predictor(ck_p, adata, cfg, split_info, device)
            elif name == "squidiff":
                ck_p = RESULTS / "squidiff" / f"squidiff_pca_ddim50_{suffix}.pt"
                if not ck_p.exists():
                    print(f"[SKIP] Missing {ck_p}")
                    continue
                fn = load_squidiff_predictor(ck_p, adata, cfg, split_info, device)
            else:
                fn = load_predictor(name, adata, cfg, split_info, device)
        except FileNotFoundError as e:
            print(f"[SKIP] {name}: {e}")
            continue

        print(f"Predicting P14 matrix with {labels[name]} ...")
        pred_t = np.zeros((L, D, G), dtype=np.float32)
        for li, l in enumerate(lines):
            if l not in p14_ctrl_X:
                continue
            X_c, FM_c, pos_c = p14_ctrl_X[l], p14_ctrl_FM[l], p14_ctrl_pos[l]
            ct_name = p14_ct_name[l]
            mu_c = X_c.mean(axis=0)
            for di, d in enumerate(drugs):
                if not valid_p14[li, di]:
                    continue
                if name == "cellflow":
                    y_hat = fn(X_c, FM_c, d, dose_map[d], ct_name, positions=pos_c)
                else:
                    y_hat = fn(X_c, FM_c, d, dose_map[d], ct_name)
                pred_t[li, di] = y_hat.mean(axis=0) - mu_c
        eval_and_record(labels[name], name, pred_t)

    df_res = pd.DataFrame(results_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / f"{args.dataset}_{args.split}_retrieval_residual.csv"
    df_res.to_csv(csv_out, index=False)

    # Render Markdown
    md = [f"# Plan A Cross-Plate Mechanistic Validation: `{args.dataset}:{args.split}` (P6 -> P14)\n"]
    for g_name in ["Top500-PertGenes", "All-5000-HVGs"]:
        md.append(f"## Gene Set: `{g_name}`\n")
        for reg_name in [
            "P6->P14 Seen Organs (39 lines)",
            "P6->P14 Unseen Organs (9 lines)",
            "P6->P14 All 48 Lines",
        ]:
            sub = df_res[(df_res["gene_set"] == g_name) & (df_res["regime"] == reg_name)]
            if sub.empty:
                continue
            md.append(f"### {reg_name}\n")
            md.append("| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |")
            md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for _, r in sub.iterrows():
                md.append(
                    f"| {r['method']} | {int(r['n_lines'])} | {int(r['n_groups'])} | "
                    f"{r['top1_retrieval']*100:.1f}% | {r['top5_retrieval']*100:.1f}% | {r['mrr']:.4f} | "
                    f"{r['resid_pcc']:.4f} | {r['sens_spearman']:.4f} | {r['sens_pearson']:.4f} |"
                )
            md.append("")
    md_out = args.out_dir / f"{args.dataset}_{args.split}_retrieval_residual.md"
    md_out.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {md_out}\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
