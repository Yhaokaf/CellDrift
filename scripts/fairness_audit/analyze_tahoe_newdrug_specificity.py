#!/usr/bin/env python3
"""Plan A Unseen-Drug Chemical Specificity & Mode-Collapse Audit (`tahoe_crossplate:split_newdrug`).

Exposes drug-blind shortcuts on seen-cell-line unseen-drug benchmarks by comparing ALL 6 strict
native learned models + Drug-Blind Cell-Line Mean + P6<->P14 Experimental Replicate Ceiling on:
  1. Mean pairwise cross-drug cosine similarity within each cell line (GT ~0.30; ~0.93+ indicates
     collapse toward a drug-blind cell-line average shift).
  2. Mean-centered Within-Cell-Line Unseen-Drug Retrieval (Top-1, Top-5, MRR across 92 unseen drugs;
     any drug-blind cell-line average cancels identically to 0 -> random Top-1 = 1.09%, Top-5 = 5.43%).
  3. Cross-Drug Specific Delta Correlation (Pearson correlation between mean-centered predicted and
     ground-truth drug deviations across the 92 unseen drugs per cell line; Drug-Blind = 0.000).
  4. Stratified by Shared Scaffold (29 drugs) vs Novel Scaffold (60 drugs), separately on P6 & P14.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import scanpy as sc
import torch

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "scripts" / "baseline"), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyze_tahoe_retrieval import load_prnet_predictor, load_squidiff_predictor  # noqa: E402
from celldrift.data import DATASET_PRESETS  # noqa: E402
from celldrift.utils import set_seed  # noqa: E402
from common import dense_slice, resolve_data_paths  # noqa: E402
from predictors import load_predictor  # noqa: E402
from protocol import RESULTS, contract  # noqa: E402


def eval_drug_specificity(
    pred_t: np.ndarray,
    true_t: np.ndarray,
    valid: np.ndarray,
    drug_mask: np.ndarray,
    gene_idx: np.ndarray,
) -> Dict[str, float]:
    """Compute cross-drug cosine, mean-centered retrieval (Top-1/Top-5/MRR), and specific-deviation PCC."""
    L = true_t.shape[0]
    P = pred_t[:, drug_mask][:, :, gene_idx].astype(np.float64)
    T = true_t[:, drug_mask][:, :, gene_idx].astype(np.float64)
    V = valid[:, drug_mask]

    cos_gt, cos_pr = [], []
    top1, top5, mrr, spec_pcc = [], [], [], []
    for li in range(L):
        v = np.where(V[li])[0]
        if len(v) < 10:
            continue
        p = P[li, v]
        t = T[li, v]
        pn = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)
        tn = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
        tri = np.triu_indices(len(v), k=1)
        cos_gt.append(float((tn @ tn.T)[tri].mean()))
        cos_pr.append(float((pn @ pn.T)[tri].mean()))

        pc = p - p.mean(axis=0, keepdims=True)
        tc = t - t.mean(axis=0, keepdims=True)
        p_norms = np.linalg.norm(pc, axis=1)
        t_norms = np.linalg.norm(tc, axis=1)
        pcn = pc / (p_norms[:, None] + 1e-12)
        tcn = tc / (t_norms[:, None] + 1e-12)
        sim = pcn @ tcn.T
        for di in range(len(v)):
            if p_norms[di] < 1e-10:
                # Drug-blind prediction -> exact random expectation
                n_d = len(v)
                top1.append(1.0 / n_d)
                top5.append(min(5.0, n_d) / n_d)
                mrr.append(float(np.mean(1.0 / np.arange(1, n_d + 1))))
                spec_pcc.append(0.0)
            else:
                rk = int((sim[di] > sim[di, di]).sum()) + 1
                top1.append(1.0 if rk == 1 else 0.0)
                top5.append(1.0 if rk <= 5 else 0.0)
                mrr.append(1.0 / rk)
                a = pc[di] - pc[di].mean()
                b = tc[di] - tc[di].mean()
                dn = np.linalg.norm(a) * np.linalg.norm(b)
                spec_pcc.append(float(np.dot(a, b) / dn) if dn > 1e-12 else 0.0)

    return {
        "n_drugs": int(drug_mask.sum()),
        "n_groups": int(V.sum()),
        "gt_cross_drug_cos": float(np.mean(cos_gt)) if cos_gt else np.nan,
        "pred_cross_drug_cos": float(np.mean(cos_pr)) if cos_pr else np.nan,
        "top1_retr": float(np.mean(top1)) if top1 else np.nan,
        "top5_retr": float(np.mean(top5)) if top5 else np.nan,
        "mrr": float(np.mean(mrr)) if mrr else np.nan,
        "spec_dev_pcc": float(np.mean(spec_pcc)) if spec_pcc else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-ctrl", type=int, default=300)
    ap.add_argument("--models", nargs="+", default=["celldrift", "cellflow", "crisp", "chemcpa", "prnet", "squidiff"])
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "plan_a_reports")
    args = ap.parse_args()

    ds, sp_key = "tahoe_crossplate", "split_newdrug"
    cfg = DATASET_PRESETS[ds]
    h5_p, _ = resolve_data_paths(ds)
    print(f"Loading {h5_p} ...", flush=True)
    adata = sc.read_h5ad(h5_p)
    _, split_info = contract(adata, cfg, ds, sp_key, args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    obs = adata.obs
    ctrl = obs[cfg.control_key].to_numpy() == 1
    plate = obs["plate"].astype(str).to_numpy()
    line = obs["cell_line"].astype(str).to_numpy()
    ct = obs[cfg.celltype_key].astype(str).to_numpy()
    drug = obs[cfg.perturbation_key].astype(str).to_numpy()
    dose = obs[cfg.dose_key].to_numpy(dtype=float)

    lines = sorted(np.unique(line[plate == "plate6"]))
    drugs = sorted(np.unique(drug[(plate == "plate6") & (~ctrl)]))
    l2i = {l: i for i, l in enumerate(lines)}
    d2i = {d: i for i, d in enumerate(drugs)}
    L, D, G = len(lines), len(drugs), adata.n_vars

    # Scaffold masks
    dr_scaf = obs.drop_duplicates("condition").set_index("condition")["scaffold_family"].astype(str).to_dict()
    mask_all = np.ones(D, dtype=bool)
    mask_shared = np.array([dr_scaf.get(d, "") == "shared" for d in drugs], dtype=bool)
    mask_novel = np.array([dr_scaf.get(d, "") == "new" for d in drugs], dtype=bool)

    # Strict train-only (P3+P9+P12) top-500 variable perturbation genes + Drug-Blind Cell-Line Mean
    rng = np.random.default_rng(args.seed)
    tr_line_deltas = np.zeros((L, G), dtype=np.float32)
    tr_gene_samples = []
    for l in lines:
        ds_l = []
        for p in ("plate3", "plate9", "plate12"):
            ic = np.where((plate == p) & (line == l) & ctrl)[0]
            it = np.where((plate == p) & (line == l) & (~ctrl))[0]
            if len(ic) >= 5 and len(it) >= 5:
                mc = np.asarray(adata.X[ic].mean(axis=0)).ravel().astype(np.float32)
                mt = np.asarray(adata.X[it].mean(axis=0)).ravel().astype(np.float32)
                ds_l.append(mt - mc)
        if ds_l:
            tr_line_deltas[l2i[l]] = np.mean(ds_l, axis=0)
            tr_gene_samples.append(tr_line_deltas[l2i[l]])
    # Also sample 200 random train drug-line deltas for active perturbation genes
    tr_trt = np.where(np.isin(plate, ["plate3", "plate9", "plate12"]) & (~ctrl))[0]
    df_tr = pd.DataFrame({"ct": ct[tr_trt], "d": drug[tr_trt], "pos": tr_trt})
    tr_ctrl_mu = {}
    for c in np.unique(ct[np.isin(plate, ["plate3", "plate9", "plate12"]) & ctrl]):
        ic = np.where((ct == c) & ctrl)[0]
        if len(ic) >= 5:
            tr_ctrl_mu[str(c)] = np.asarray(adata.X[ic].mean(axis=0)).ravel().astype(np.float32)
    tr_d_vecs = []
    for (c, d), sub in df_tr.groupby(["ct", "d"], observed=True):
        if len(sub) > 5 and str(c) in tr_ctrl_mu and len(tr_d_vecs) < 600:
            mt = np.asarray(adata.X[sub["pos"].to_numpy()].mean(axis=0)).ravel().astype(np.float32)
            tr_d_vecs.append(mt - tr_ctrl_mu[str(c)])
    top500_genes = np.argsort(np.stack(tr_d_vecs).var(axis=0))[-500:]
    all_genes = np.arange(G)

    # Collect P6 and P14 control pools & ground-truth tensors
    ctrl_pools = {}
    true_t = {"plate6": np.zeros((L, D, G), dtype=np.float32), "plate14": np.zeros((L, D, G), dtype=np.float32)}
    valid_t = {"plate6": np.zeros((L, D), dtype=bool), "plate14": np.zeros((L, D), dtype=bool)}
    ct_name_map = {"plate6": {}, "plate14": {}}
    dose_map = {}

    for pl in ("plate6", "plate14"):
        for l in lines:
            ic = np.where((plate == pl) & (line == l) & ctrl)[0]
            if len(ic) < 5:
                continue
            cname = str(ct[ic[0]])
            ct_name_map[pl][l] = cname
            if len(ic) > args.max_ctrl:
                pos = np.sort(rng.choice(len(ic), args.max_ctrl, replace=False))
                sel = ic[pos]
            else:
                pos = np.arange(len(ic))
                sel = ic
            Xc = dense_slice(adata.X, sel)
            FMc = np.asarray(adata.obsm[cfg.fm_key][sel], dtype=np.float32)
            mu_full = np.asarray(adata.X[ic].mean(axis=0)).ravel().astype(np.float32)
            ctrl_pools[(pl, l)] = (Xc, FMc, pos, mu_full)

    ood_trt = np.where(np.isin(plate, ["plate6", "plate14"]) & (~ctrl))[0]
    df_o = pd.DataFrame({"p": plate[ood_trt], "l": line[ood_trt], "d": drug[ood_trt], "pos": ood_trt})
    for (pl, l, d), sub in df_o.groupby(["p", "l", "d"], observed=True):
        if l not in l2i or d not in d2i or len(sub) <= 5 or (pl, l) not in ctrl_pools:
            continue
        rows = sub["pos"].to_numpy()
        li, di = l2i[l], d2i[d]
        mu_full = ctrl_pools[(pl, l)][3]
        true_t[pl][li, di] = np.asarray(adata.X[rows].mean(axis=0)).ravel().astype(np.float32) - mu_full
        valid_t[pl][li, di] = True
        dose_map[d] = float(dose[rows[0]])

    rows_out = []

    def record(label: str, family: str, pred_p6: np.ndarray, pred_p14: np.ndarray, v_override=None):
        for pl, P_pl, T_pl, V_pl in [
            ("Plate 6", pred_p6, true_t["plate6"], valid_t["plate6"]),
            ("Plate 14", pred_p14, true_t["plate14"], valid_t["plate14"]),
        ]:
            Vm = V_pl if v_override is None else (V_pl & v_override)
            for scaf_lbl, dmask in [
                ("All 92 Unseen Drugs", mask_all),
                ("Shared Scaffold (29)", mask_shared),
                ("Novel Scaffold (60)", mask_novel),
            ]:
                for g_lbl, g_idx in [("Top500-PertGenes", top500_genes), ("All-5000-HVGs", all_genes)]:
                    m = eval_drug_specificity(P_pl, T_pl, Vm, dmask, g_idx)
                    rows_out.append({"plate": pl, "scaffold": scaf_lbl, "gene_set": g_lbl, "family": family, "method": label, **m})

    # Experimental Replicate Ceiling (P14 predicting P6, P6 predicting P14)
    v_both = valid_t["plate6"] & valid_t["plate14"]
    record("Experimental Replicate (P6<->P14 Ceiling)", "ceiling", true_t["plate14"], true_t["plate6"], v_override=v_both)

    # Drug-Blind Cell-Line Mean
    db_pred = np.broadcast_to(tr_line_deltas[:, None, :], (L, D, G)).copy()
    record("Drug-Blind Cell-Line Mean", "drug_blind_cl", db_pred, db_pred)

    suffix = f"{ds}_{sp_key}_s{args.seed}"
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
        if name == "prnet":
            fn = load_prnet_predictor(RESULTS / "prnet" / f"prnet_guss_{suffix}.pt", adata, cfg, split_info, device)
        elif name == "squidiff":
            fn = load_squidiff_predictor(RESULTS / "squidiff" / f"squidiff_pca_ddim50_{suffix}.pt", adata, cfg, split_info, device)
        else:
            fn = load_predictor(name, adata, cfg, split_info, device)

        print(f"Predicting P6 & P14 unseen-drug matrices with {labels[name]} ...", flush=True)
        preds = {"plate6": np.zeros((L, D, G), dtype=np.float32), "plate14": np.zeros((L, D, G), dtype=np.float32)}
        for pl in ("plate6", "plate14"):
            for li, l in enumerate(lines):
                if (pl, l) not in ctrl_pools:
                    continue
                Xc, FMc, pos, _ = ctrl_pools[(pl, l)]
                cname = ct_name_map[pl][l]
                mu_c = Xc.mean(axis=0)
                for di, d in enumerate(drugs):
                    if not valid_t[pl][li, di]:
                        continue
                    if name == "cellflow":
                        yh = fn(Xc, FMc, d, dose_map[d], cname, positions=pos)
                    else:
                        yh = fn(Xc, FMc, d, dose_map[d], cname)
                    preds[pl][li, di] = yh.mean(axis=0) - mu_c
        record(labels[name], name, preds["plate6"], preds["plate14"])

    df = pd.DataFrame(rows_out)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "tahoe_crossplate_split_newdrug_specificity.csv"
    df.to_csv(csv_out, index=False)

    # Render Markdown (macro-averaged across P6 & P14 plus per-plate)
    md = ["# Plan A Unseen-Drug Chemical Specificity & Mode-Collapse Audit (`tahoe_crossplate:split_newdrug`)\n"]
    for g_lbl in ["Top500-PertGenes", "All-5000-HVGs"]:
        md.append(f"## Gene Set: `{g_lbl}` (P6 & P14 Mean)\n")
        for scaf_lbl in ["All 92 Unseen Drugs", "Shared Scaffold (29)", "Novel Scaffold (60)"]:
            sub = df[(df["gene_set"] == g_lbl) & (df["scaffold"] == scaf_lbl)]
            agg = sub.groupby(["family", "method"], sort=False, as_index=False)[
                ["gt_cross_drug_cos", "pred_cross_drug_cos", "top1_retr", "top5_retr", "mrr", "spec_dev_pcc"]
            ].mean()
            md.append(f"### {scaf_lbl}\n")
            md.append("| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |")
            md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for _, r in agg.iterrows():
                md.append(
                    f"| {r['method']} | {r['gt_cross_drug_cos']:.3f} | {r['pred_cross_drug_cos']:.3f} | "
                    f"{r['top1_retr']*100:.2f}% | {r['top5_retr']*100:.2f}% | {r['mrr']:.4f} | {r['spec_dev_pcc']:.4f} |"
                )
            md.append("")
    md_out = args.out_dir / "tahoe_crossplate_split_newdrug_specificity.md"
    md_out.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {md_out}\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
