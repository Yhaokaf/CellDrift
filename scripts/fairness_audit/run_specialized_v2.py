"""Secondary analyses with matched native runs only."""

from __future__ import annotations
import argparse
from collections import defaultdict
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import wilcoxon
from native import DATASET_PRESETS, resolve_data_paths
from predictors import load_predictor
from protocol import contract, RESULTS, ROOT
from build_audit_tables import records
from celldrift.data import infer_ood_cell_types
from celldrift.metrics import PerturbationEvaluator

sys.path.insert(0, str(ROOT / "scripts"))
from run_icml_analyses import compute_cov_metrics, safe_corr


def predictors(adata, cfg, split, device, seed, models):
    info = contract(adata, cfg, cfg.name, split, seed)[1]
    funcs = {name: load_predictor(name, adata, cfg, info, device) for name in models}
    ev = PerturbationEvaluator(adata, cfg=cfg, split_key=split, device=str(device))
    deltas = ev.train_drug_deltas

    def additive(X, FM, drug, dose, ct):
        k = f"{drug}_{dose}" if cfg.additive_key == "drug_dose_name" else drug
        return np.maximum(X + deltas[k], 0) if k in deltas else X

    funcs["naive_additive"] = additive
    return funcs


def run_cov_v2(device, seed, models, out_root):
    out_dir = out_root / "coexpression"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    sp_key = "split2"
    for ds in ("neurips", "tahoe_plate3"):
        cfg = DATASET_PRESETS[ds]
        adata = sc.read_h5ad(resolve_data_paths(ds)[0])
        funcs = predictors(adata, cfg, sp_key, device, seed, models)
        obs = adata.obs
        sp_v = obs[sp_key].astype(str).values
        ct_v = obs[cfg.celltype_key].astype(str).values
        ctrl_v = obs[cfg.control_key].values == 1
        cond_v = obs[cfg.perturbation_key].astype(str).values
        dose_v = obs[cfg.dose_key].astype(float).values
        X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        fm_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
        de_dict = adata.uns[cfg.degs_key]
        var_to_i = {str(g): i for i, g in enumerate(adata.var_names)}

        ood_cts = sorted(infer_ood_cell_types(adata, cfg, sp_key))
        rng = np.random.default_rng(seed)
        per_method = defaultdict(list)

        for ct in ood_cts:
            all_c_idx = np.flatnonzero((sp_v == "ood") & ctrl_v & (ct_v == ct))
            if len(all_c_idx) < 30:
                continue
            sub_local = (
                rng.choice(len(all_c_idx), size=min(800, len(all_c_idx)), replace=False)
                if len(all_c_idx) > 800
                else np.arange(len(all_c_idx))
            )
            c_idx = all_c_idx[sub_local]
            Xc = (
                X_csr[c_idx].toarray().astype(np.float32)
                if sp.issparse(X_csr)
                else X_csr[c_idx].astype(np.float32)
            )
            FMc = fm_all[c_idx]

            t_ct = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == ct))
            for drug in sorted(np.unique(cond_v[t_ct])):
                t_idx = t_ct[cond_v[t_ct] == drug]
                if len(t_idx) < 25:
                    continue
                comb = f"{ct}_{drug}"
                if comb not in de_dict:
                    continue
                de_idx = np.array(
                    [var_to_i[g] for g in de_dict[comb] if g in var_to_i][:50], dtype=np.int64
                )
                if len(de_idx) < 20:
                    continue
                Xt = (
                    X_csr[t_idx].toarray().astype(np.float32)
                    if sp.issparse(X_csr)
                    else X_csr[t_idx].astype(np.float32)
                )
                dose = float(np.median(dose_v[t_idx]))

                for name, fn in funcs.items():
                    kwargs = {"positions": sub_local} if name == "cellflow" else {}
                    y = fn(Xc, FMc, drug, dose, ct, **kwargs)
                    per_method[name].append(compute_cov_metrics(Xc, Xt, y, de_idx))

        for m_name, m_list in per_method.items():
            sub = pd.DataFrame(m_list)
            rec = {"dataset": ds, "split": sp_key, "method": m_name, "n_groups": len(sub)}
            for col in sub.columns:
                rec[col] = float(sub[col].mean())
            rows.append(rec)
            print(
                f"  [CoExpr v2 | {ds}:{sp_key} | {m_name:34s}] n={len(sub):3d} | "
                f"CovFrob={rec['cov_frob_err']:.3f} dCovPCC={rec['delta_cov_pcc']:+.4f} "
                f"dVarPCC={rec['delta_var_pcc']:+.4f} CorrPCC={rec['gene_corr_pcc']:+.4f} CorrMAE={rec['gene_corr_mae']:.4f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "coexpression_fidelity_v2.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 2. SciPlex3 K562 4-Dose Response Curves v2
# ---------------------------------------------------------------------------
def run_dose_v2(device, seed, models, out_root):
    out_dir = out_root / "dose_response"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Specialized v2: SciPlex3 K562 4-Dose Response Curves] ===", flush=True)

    cfg = DATASET_PRESETS["sciplex3"]
    adata = sc.read_h5ad(resolve_data_paths(cfg.name)[0])
    funcs = predictors(adata, cfg, "split2", device, seed, models)
    obs = adata.obs
    sp_v = obs["split2"].astype(str).values
    ct_v = obs[cfg.celltype_key].astype(str).values
    ctrl_v = obs[cfg.control_key].values == 1
    cond_v = obs[cfg.perturbation_key].astype(str).values
    dose_v = obs[cfg.dose_key].astype(float).values
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    fm_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)

    all_c_idx = np.flatnonzero((sp_v == "ood") & ctrl_v & (ct_v == "K562"))
    Xc = (
        X_csr[all_c_idx].toarray().astype(np.float32)
        if sp.issparse(X_csr)
        else X_csr[all_c_idx].astype(np.float32)
    )
    FMc = fm_all[all_c_idx]
    mu_c = Xc.mean(axis=0)

    doses_sorted = [0.001, 0.01, 0.1, 1.0]
    dose_labels = ["10nM", "100nM", "1uM", "10uM"]
    t_ct = np.flatnonzero((sp_v == "ood") & (~ctrl_v) & (ct_v == "K562"))
    gt_mat = {}
    methods_pred = defaultdict(dict)

    for drug in sorted(np.unique(cond_v[t_ct])):
        d_mask = t_ct[cond_v[t_ct] == drug]
        gt_4, ok = [], True
        for dv in doses_sorted:
            sub = d_mask[np.isclose(dose_v[d_mask], dv)]
            if len(sub) <= 5:
                ok = False
                break
            mu_t = np.asarray(X_csr[sub].mean(axis=0)).ravel().astype(np.float32)
            gt_4.append(float(np.linalg.norm(mu_t - mu_c)))
        if not ok:
            continue
        gt_mat[drug] = np.array(gt_4, dtype=np.float64)

        for name, fn in funcs.items():
            vals = []
            for dv in doses_sorted:
                actual = float(dose_v[d_mask[np.isclose(dose_v[d_mask], dv)][0]])
                y = fn(Xc, FMc, drug, actual, "K562")
                vals.append(float(np.linalg.norm(y.mean(0) - mu_c)))
            methods_pred[name][drug] = np.array(vals)

    drug_list = sorted(gt_mat.keys())
    top30 = sorted(drug_list, key=lambda d: -gt_mat[d][-1])[:30]
    gt_mono = float(np.mean([gt_mat[d][-1] > gt_mat[d][0] for d in top30]))

    rows = []
    for m_name, p_dict in methods_pred.items():
        common_d = [d for d in drug_list if d in p_dict]
        t30 = [d for d in top30 if d in p_dict]
        c_prs, c_sps, monos = [], [], []
        for d in t30:
            pr, sp_c = safe_corr(gt_mat[d], p_dict[d])
            c_prs.append(pr)
            c_sps.append(sp_c)
            monos.append(float(p_dict[d][-1] > p_dict[d][0]))
        rank_sp = {}
        for di, dlbl in enumerate(dose_labels):
            _, sp_r = safe_corr(
                np.array([gt_mat[d][di] for d in common_d]), np.array([p_dict[d][di] for d in common_d])
            )
            rank_sp[f"rank_sp_{dlbl}"] = sp_r
        flat_pcc, flat_sp = safe_corr(
            np.concatenate([gt_mat[d] for d in common_d]), np.concatenate([p_dict[d] for d in common_d])
        )
        rec = {
            "method": m_name,
            "n_drugs": len(common_d),
            "top30_curve_pcc": float(np.mean(c_prs)),
            "top30_curve_sp": float(np.mean(c_sps)),
            "top30_mono_rate": float(np.mean(monos)),
            "gt_top30_mono_rate": gt_mono,
            "global_pcc": flat_pcc,
            "global_sp": flat_sp,
            **rank_sp,
        }
        rows.append(rec)
        print(
            f"  [Dose v2 | {m_name:36s}] Top30PCC={rec['top30_curve_pcc']:.3f} Mono={rec['top30_mono_rate']:.2f} "
            f"GlobPCC={flat_pcc:.3f} GlobSp={flat_sp:.3f} 10uM_Sp={rec['rank_sp_10uM']:.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sciplex3_k562_dose_response_v2.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Tahoe-100M Paired Wilcoxon Significance & MOA Breakdown v2
# ---------------------------------------------------------------------------
def run_tahoe_wilcoxon_and_moa_v2(seed, out_root):
    out_dir = out_root / "tahoe_moa_wilcoxon"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Specialized v2: Tahoe-100M Paired Wilcoxon & MOA Breakdown] ===", flush=True)

    splits = ["split", "split2", "split3"]
    groups = defaultdict(list)
    for item, pg in records(RESULTS, seed):
        if item["dataset"] == "tahoe_plate3" and item["split"] in splits:
            pg["split_name"] = item["split"]
            groups[item["method"]].append(pg)
    tables = {}
    for lbl, dfs in groups.items():
        df = pd.concat(dfs, ignore_index=True)
        if set(df.split_name) != set(splits):
            raise ValueError(f"Incomplete Tahoe folds for {lbl}")
        df["key"] = list(zip(df.split_name, df.comb, df.dose))
        tables[lbl] = df
    if "CellDrift (Full)" not in tables:
        raise FileNotFoundError("Missing matched CellDrift results")
    cd_idx = tables["CellDrift (Full)"].set_index("key")
    w_rows = []
    metrics = [
        ("r2score_de", True),
        ("mse_de", False),
        ("pearson_delta_de", True),
        ("energy_de", False),
        ("cov_frob_err_de", False),
        ("var_ratio_all", "closer_to_1"),
    ]
    for lbl, df_b in tables.items():
        if lbl == "CellDrift (Full)":
            continue
        b_idx = df_b.set_index("key")
        if set(cd_idx.index) != set(b_idx.index):
            raise ValueError("Unmatched groups")
        common = cd_idx.index
        for m_col, mode in metrics:
            if m_col not in cd_idx.columns or m_col not in b_idx.columns:
                continue
            v_cd = cd_idx.loc[common, m_col].astype(float).values
            v_b = b_idx.loc[common, m_col].astype(float).values
            ok = np.isfinite(v_cd) & np.isfinite(v_b)
            v_cd, v_b = v_cd[ok], v_b[ok]
            if len(v_cd) < 10:
                continue
            if mode == "closer_to_1":
                diff = np.abs(1.0 - v_b) - np.abs(1.0 - v_cd)
                win = float(np.mean(np.abs(1.0 - v_cd) < np.abs(1.0 - v_b))) * 100.0
            elif mode:
                diff = v_cd - v_b
                win = float(np.mean(v_cd > v_b)) * 100.0
            else:
                diff = v_b - v_cd
                win = float(np.mean(v_cd < v_b)) * 100.0
            nz = diff[diff != 0]
            pval = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 10 else 1.0
            w_rows.append(
                {
                    "comparator": lbl,
                    "metric": m_col,
                    "n_groups": int(len(v_cd)),
                    "celldrift_mean": float(np.mean(v_cd)),
                    "baseline_mean": float(np.mean(v_b)),
                    "win_rate_pct": win,
                    "wilcoxon_p": pval,
                }
            )
    pd.DataFrame(w_rows).to_csv(out_dir / "tahoe_wilcoxon_v2.csv", index=False)

    # MOA breakdown
    h5_p, _ = resolve_data_paths("tahoe_plate3")
    ad_t = sc.read_h5ad(h5_p, backed="r")
    obs = ad_t.obs
    drug_moa = (
        obs.loc[obs["control"] == 0, ["condition", "moa_fine"]]
        .drop_duplicates("condition")
        .set_index("condition")["moa_fine"]
        .to_dict()
    )
    moa_rows = []
    for lbl, df in tables.items():
        d2 = df.copy()
        d2["moa_fine"] = d2["drug"].map(drug_moa).fillna("unclear")
        for moa, sub in d2.groupby("moa_fine"):
            if len(sub) < 15:
                continue
            moa_rows.append(
                {
                    "moa_fine": moa,
                    "method": lbl,
                    "n_groups": len(sub),
                    "r2_de50": float(sub["r2score_de"].mean()),
                    "mse_de50": float(sub["mse_de"].mean()),
                    "pr_delta_de50": float(sub["pearson_delta_de"].mean()),
                    "energy_de50": float(sub["energy_de"].mean()),
                    "cov_frob": (
                        float(sub["cov_frob_err_de"].mean())
                        if "cov_frob_err_de" in sub.columns
                        else np.nan
                    ),
                }
            )
    pd.DataFrame(moa_rows).to_csv(out_dir / "tahoe_moa_breakdown_v2.csv", index=False)
    print(f"[Specialized v2] Saved Wilcoxon & MOA tables -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def run_pbmc_v2(device, seed, out_root):
    from run_pbmc_bench_transfer import PBMC_PATH, compute_delta_metrics

    out_dir = out_root / "pbmc_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = DATASET_PRESETS["neurips"]
    nips = sc.read_h5ad(resolve_data_paths(cfg.name)[0])
    pb = sc.read_h5ad(str(PBMC_PATH))
    pb_gnames = pb.var["gene_name"].astype(str).values
    seen_g = {}
    for i, g in enumerate(pb_gnames):
        if g not in seen_g:
            seen_g[g] = i
    nips_over_idx, pb_over_idx, over_names = [], [], []
    for ni, g in enumerate(nips.var_names.astype(str).values):
        if g in seen_g:
            nips_over_idx.append(ni)
            pb_over_idx.append(seen_g[g])
            over_names.append(g)
    nips_over_idx = np.array(nips_over_idx, dtype=np.int64)
    pb_over_idx = np.array(pb_over_idx, dtype=np.int64)
    over_name_to_pos = {g: i for i, g in enumerate(over_names)}

    pb_X = pb.X.tocsr() if sp.issparse(pb.X) else np.asarray(pb.X, dtype=np.float32)
    pb_fm = np.asarray(pb.obsm["X_scGPT_blood"], dtype=np.float32)
    pb_methods = pb.obs["Method"].astype(str).values
    pb_cts = pb.obs["cell_type"].astype(str).values
    pb_pools = {}
    for meth in sorted(np.unique(pb_methods)):
        for pb_ct in sorted(np.unique(pb_cts)):
            idx = np.flatnonzero((pb_methods == meth) & (pb_cts == pb_ct))
            if len(idx) >= 15:
                mu_b = np.asarray(pb_X[idx].mean(axis=0)).ravel()[pb_over_idx].astype(np.float32)
                pb_pools[(meth, pb_ct)] = {"mu_bench": mu_b, "fm": pb_fm[idx], "idx": idx}

    nips_X = nips.X.tocsr() if sp.issparse(nips.X) else np.asarray(nips.X, dtype=np.float32)
    n_ct = nips.obs[cfg.celltype_key].astype(str).values
    n_ctrl = nips.obs[cfg.control_key].values == 1
    n_cond = nips.obs[cfg.perturbation_key].astype(str).values
    n_dose = nips.obs[cfg.dose_key].astype(float).values
    de_dict = nips.uns[cfg.degs_key]

    eval_specs = {
        "split": [("CD14+ monocyte", "Myeloid cells"), ("CD16+ monocyte", "Myeloid cells")],
        "split2": [("B cell", "B cells"), ("CD4+ T cell", "T cells CD4+")],
        "split3": [("Natural killer cell", "NK cells"), ("Cytotoxic T cell", "T cells CD8+")],
    }
    summary_rows = []
    for sp_key, ct_pairs in eval_specs.items():
        proto = "unseen_" + sp_key
        mask = nips.obs[sp_key].to_numpy() == "ood"
        funcs = predictors(nips, cfg, sp_key, device, seed, ["celldrift", "crisp"])
        nips_ref = {}
        for ct in sorted(np.unique(n_ct[mask])):
            c_idx = np.flatnonzero(mask & n_ctrl & (n_ct == ct))
            ctrl_mu = np.asarray(nips_X[c_idx].mean(axis=0)).ravel()[nips_over_idx].astype(np.float32)
            t_idx_all = np.flatnonzero(mask & (~n_ctrl) & (n_ct == ct))
            for drug in sorted(np.unique(n_cond[t_idx_all])):
                comb = f"{ct}_{drug}"
                if comb not in de_dict:
                    continue
                d_idx = t_idx_all[n_cond[t_idx_all] == drug]
                if len(d_idx) < 10:
                    continue
                mu_t = np.asarray(nips_X[d_idx].mean(axis=0)).ravel()[nips_over_idx].astype(np.float32)
                yt_d = mu_t - ctrl_mu
                de_g = [over_name_to_pos[g] for g in de_dict[comb] if g in over_name_to_pos]
                if len(de_g) < 10:
                    continue
                up_c = np.flatnonzero((yt_d > 0.05) & (mu_t > 0.1))
                up_ord = (
                    up_c[np.argsort(-yt_d[up_c])[:25]]
                    if len(up_c) >= 5
                    else np.array([], dtype=np.int64)
                )
                nips_ref[(ct, drug)] = {
                    "yt_delta": yt_d,
                    "dose": float(np.median(n_dose[d_idx])),
                    "idx_de": np.array(de_g[:50], dtype=np.int64),
                    "idx_up25": up_ord,
                }

        for m_lbl, fn in funcs.items():
            recs = []
            for meth in sorted(np.unique(pb_methods)):
                for pb_ct, nips_ct in ct_pairs:
                    if (meth, pb_ct) not in pb_pools:
                        continue
                    pool = pb_pools[(meth, pb_ct)]
                    # Map PBMC expression into the training feature order.
                    # Unmeasured features are zero-filled and excluded from scoring.
                    sub = pb_X[pool["idx"]][:, pb_over_idx]
                    X = np.zeros((len(pool["idx"]), nips.n_vars), dtype=np.float32)
                    X[:, nips_over_idx] = sub.toarray() if sp.issparse(sub) else sub
                    for (rct, drug), ref in nips_ref.items():
                        if rct != nips_ct:
                            continue
                        y = fn(X, pool["fm"], drug, ref["dose"], rct)
                        yp_d = y.mean(0)[nips_over_idx] - pool["mu_bench"]
                        m_res = compute_delta_metrics(
                            ref["yt_delta"], yp_d, ref["idx_de"], ref["idx_up25"]
                        )
                        recs.append(m_res)
            if recs:
                df_r = pd.DataFrame(recs)
                row = {"protocol": proto, "split": sp_key, "method": m_lbl, "n_eval": len(df_r)}
                for c in df_r.columns:
                    row[c] = float(df_r[c].mean())
                summary_rows.append(row)
                print(
                    f"  [PBMC v2 | {proto:13s} | {m_lbl:38s}] n={len(df_r):4d} | "
                    f"SignAcc={row['sign_acc_de']:.4f} PrD={row['pr_delta_de']:.4f} SpD={row['sp_delta_de']:.4f} Up25={row['up25_pr_d']:.4f}",
                    flush=True,
                )

    df_out = pd.DataFrame(summary_rows)
    df_out.to_csv(out_dir / "pbmc_bench_v2_summary.csv", index=False)
    return df_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--modules",
        nargs="+",
        default=["cov", "dose", "tahoe_moa", "pbmc"],
        choices=["cov", "dose", "tahoe_moa", "pbmc"],
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument(
        "--models",
        nargs="+",
        choices=["celldrift", "crisp", "chemcpa", "cellflow"],
        default=["celldrift", "crisp", "chemcpa", "cellflow"],
        help="Covariance and dose models",
    )
    args = ap.parse_args()
    out_root = RESULTS / "specialized" / f"s{args.seed}"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if "cov" in args.modules:
        run_cov_v2(device, args.seed, args.models, out_root)
    if "dose" in args.modules:
        run_dose_v2(device, args.seed, args.models, out_root)
    if "tahoe_moa" in args.modules:
        run_tahoe_wilcoxon_and_moa_v2(args.seed, out_root)
    if "pbmc" in args.modules:
        run_pbmc_v2(device, args.seed, out_root)


if __name__ == "__main__":
    main()
