"""Unified Fairness Audit Evaluator computing ALL Section-7 metrics in a single pass.

Wraps unmodified `celldrift.metrics.PerturbationEvaluator` and `CleanDEGAuditor` while
capturing in the same evaluation pass:
  - Raw unclipped R²_all (`r2score_raw`) and Raw R²_de50 / R²_de100
  - Top-50 DEG Single-Cell Gene-Gene Covariance Frobenius Error (`cov_frob_err_de`)
  - Top-50 DEG Pairwise Gene-Gene Pearson Correlation MAE (`gene_corr_mae_de`)
  - Inference wall-clock time (`infer_elapsed_sec`) and peak GPU VRAM (`peak_vram_mb`)

Native results are isolated from historical diagnostics.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

CELLDRIFT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = CELLDRIFT_ROOT / "scripts" / "baseline"
for p in (str(CELLDRIFT_ROOT), str(BASELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.data import DatasetConfig  # noqa: E402
from celldrift.metrics import CleanDEGAuditor, PerturbationEvaluator, safe_r2  # noqa: E402
from celldrift.utils import save_json  # noqa: E402


def _audit_key(ct: str, drug: str, dose: float) -> Tuple[str, str, float]:
    return (str(ct), str(drug), float(dose))


def _cov_and_corr_metrics(X_true_de: np.ndarray, X_pred_de: np.ndarray) -> Tuple[float, float]:
    """Compute Top-50 DEG Covariance Frobenius Error and off-diagonal Gene Correlation MAE."""
    if X_true_de.shape[0] < 3 or X_pred_de.shape[0] < 3 or X_true_de.shape[1] < 2:
        return float("nan"), float("nan")
    C_t = np.cov(X_true_de, rowvar=False)
    C_p = np.cov(X_pred_de, rowvar=False)
    cov_frob = float(np.linalg.norm(C_p - C_t, ord="fro"))

    def _safe_corrmat(M: np.ndarray) -> np.ndarray:
        s = M.std(axis=0)
        s = np.where(s < 1e-6, 1.0, s)
        Z = (M - M.mean(axis=0, keepdims=True)) / s
        return (Z.T @ Z) / max(len(M) - 1, 1)

    triu = np.triu_indices(X_true_de.shape[1], k=1)
    R_t = _safe_corrmat(X_true_de)[triu]
    R_p = _safe_corrmat(X_pred_de)[triu]
    corr_mae = float(np.mean(np.abs(R_p - R_t)))
    return cov_frob, corr_mae


@torch.no_grad()
def evaluate_fairness_unified(
    adata,
    cfg: DatasetConfig,
    split_key: str,
    predict_fn: Callable[[np.ndarray, np.ndarray, str, float, str], np.ndarray],
    *,
    method_name: str,
    seed: int = 1327,
    strict_ood: bool = True,
    device: str = "cuda",
    eval_splits: Sequence[str] = ("ood",),
    run_clean_deg: bool = True,
    extra_meta: Optional[Dict] = None,
    evaluator: Optional[PerturbationEvaluator] = None,
    auditor: Optional[CleanDEGAuditor] = None,
) -> Tuple[Dict, Dict[str, pd.DataFrame]]:
    """Run unified evaluation + CleanDEG + Raw R²_all + Covariance Frobenius + Gene Corr MAE."""
    from celldrift.utils import set_seed

    set_seed(seed)
    dev_str = device if torch.cuda.is_available() else "cpu"
    if evaluator is None:
        evaluator = PerturbationEvaluator(adata, cfg=cfg, split_key=split_key, device=dev_str)

    if run_clean_deg and ("ood" in eval_splits) and auditor is None:
        auditor = CleanDEGAuditor(evaluator, seed=seed)

    # Pre-index OOD groups for single-pass covariance, raw R²_all, and CleanDEG capture
    ood_group_lookup: Dict[Tuple[str, str, float], Dict] = {}
    for g in evaluator.eval_groups["ood"]["groups"]:
        ood_group_lookup[_audit_key(g["cell_type"], g["drug"], g["dose"])] = g

    audit_cache: Dict[Tuple[str, str, float], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sub_idx_cpu: Dict[str, np.ndarray] = {}
    union_genes_by_key: Dict[Tuple[str, str, float], np.ndarray] = {}
    ood_cts_set = set(evaluator.eval_groups["ood"]["ctrl_pools"].keys())

    if auditor is not None:
        for ct, pool in auditor.ctrl_gpu.items():
            sub_idx_cpu[ct] = pool["sub_idx"].detach().cpu().numpy()
        for meta in auditor.group_meta:
            g = meta["g"]
            k = _audit_key(meta["ct"], g["drug"], g["dose"])
            all_idx = [arr for arr in meta["p_idxs"].values() if len(arr) > 0]
            union_genes_by_key[k] = (
                np.unique(np.concatenate(all_idx)) if all_idx else np.array([], dtype=np.int64)
            )

    extra_ood_rows: Dict[Tuple[str, str, float], Dict[str, float]] = {}
    if torch.cuda.is_available() and dev_str.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(torch.device(dev_str))

    t_infer_total = 0.0

    def _wrapped_predict(
        X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str
    ) -> np.ndarray:
        nonlocal t_infer_total
        t0 = time.perf_counter()
        preds = predict_fn(X_c, FM_c, drug, dose, ct)
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        preds = np.asarray(preds, dtype=np.float32)
        if preds.shape != X_c.shape or not np.isfinite(preds).all():
            raise ValueError(f"Invalid predictions for {ct}/{drug}/{dose}")
        t_infer_total += time.perf_counter() - t0

        k = _audit_key(ct, drug, dose)
        if ct in ood_cts_set and k in ood_group_lookup and k not in extra_ood_rows:
            g = ood_group_lookup[k]
            idx_de = g["idx_de"]
            yt_m = g["y_true_mean"]
            yp_m = preds.mean(axis=0)
            r2_all_raw = safe_r2(yt_m, yp_m)

            # Cap cell count at 800 for fast, exact covariance computation matching run_icml_analyses.py
            Xt_de = g["X_true"][:800, idx_de]
            Yp_de = preds[:800, idx_de]
            cov_frob, corr_mae = _cov_and_corr_metrics(Xt_de, Yp_de)
            extra_ood_rows[k] = {
                "r2score_raw": r2_all_raw,
                "cov_frob_err_de": cov_frob,
                "gene_corr_mae_de": corr_mae,
            }

        if (
            auditor is not None
            and ct in ood_cts_set
            and k in union_genes_by_key
            and k not in audit_cache
        ):
            sidx = sub_idx_cpu[ct]
            yp_sub = preds[sidx]
            mu_p = preds.mean(axis=0).astype(np.float32)
            std_p = yp_sub.std(axis=0).astype(np.float32)
            cols = union_genes_by_key[k]
            sub_cols = (
                yp_sub[:, cols].copy() if len(cols) > 0 else np.zeros((len(yp_sub), 0), dtype=np.float32)
            )
            audit_cache[k] = (mu_p, std_p, cols, sub_cols)

        return preds

    summary, per_group_dfs = evaluator.evaluate(_wrapped_predict, splits=tuple(eval_splits))

    # Merge extra OOD metrics cleanly into summary["ood"] and per_group_dfs["ood"]
    if "ood" in summary and extra_ood_rows:
        df_ood = per_group_dfs["ood"]
        r2_raws, cov_frobs, corr_maes = [], [], []
        for g in evaluator.eval_groups["ood"]["groups"]:
            k = _audit_key(g["cell_type"], g["drug"], g["dose"])
            rec = extra_ood_rows.get(k, {})
            r2_raws.append(rec.get("r2score_raw", float("nan")))
            cov_frobs.append(rec.get("cov_frob_err_de", float("nan")))
            corr_maes.append(rec.get("gene_corr_mae_de", float("nan")))
        groups = evaluator.eval_groups["ood"]["groups"]
        if len(df_ood) != len(groups) or list(df_ood["comb"]) != [g["comb"] for g in groups]:
            raise ValueError("Unexpected group order")
        df_ood["dose"] = [float(g["dose"]) for g in groups]
        if len(r2_raws) == len(df_ood):
            df_ood["r2score_raw"] = r2_raws
            df_ood["cov_frob_err_de"] = cov_frobs
            df_ood["gene_corr_mae_de"] = corr_maes
        summary["ood"]["r2score_raw"] = float(np.nanmean(r2_raws))
        summary["ood"]["cov_frob_err_de"] = float(np.nanmean(cov_frobs))
        summary["ood"]["gene_corr_mae_de"] = float(np.nanmean(corr_maes))

    if auditor is not None:
        num_genes = int(adata.shape[1])
        aud_dev = auditor.device

        def _cached_pred_gpu(pool, drug: str, dose: float, ct: str):
            k = _audit_key(ct, drug, dose)
            if k in audit_cache:
                mu_p, std_p, cols, sub_cols = audit_cache[k]
                buf = torch.zeros((sub_cols.shape[0], num_genes), dtype=torch.float32, device=aud_dev)
                if len(cols) > 0:
                    cols_t = torch.from_numpy(cols).long().to(aud_dev)
                    buf[:, cols_t] = torch.from_numpy(sub_cols).to(aud_dev)
                return mu_p, std_p, buf
            X_c = pool["X_full"].detach().cpu().numpy()
            FM_c = pool["FM_full"].detach().cpu().numpy()
            preds = predict_fn(X_c, FM_c, drug, dose, ct)
            Y = torch.from_numpy(np.asarray(preds, dtype=np.float32)).to(aud_dev)
            Yp_sub = Y[pool["sub_idx"]]
            return Y.mean(0).cpu().numpy(), Yp_sub.std(0, unbiased=False).cpu().numpy(), Yp_sub

        summary["clean_deg_audit"] = auditor.audit_predictor(_cached_pred_gpu)

    if strict_ood and "ood" in eval_splits and not extra_ood_rows:
        raise ValueError("No evaluable OOD groups")
    peak_vram_mb = 0.0
    if torch.cuda.is_available() and dev_str.startswith("cuda"):
        peak_vram_mb = round(torch.cuda.max_memory_allocated(torch.device(dev_str)) / (1024**2), 1)

    from protocol import contract

    if strict_ood:
        summary["split_info"] = contract(adata, cfg, cfg.name, split_key, seed)[1]
    summary["method"] = method_name
    summary["dataset"] = cfg.name
    summary["split"] = split_key
    summary["seed"] = int(seed)
    summary["strict_ood"] = bool(strict_ood)
    summary["infer_elapsed_sec"] = round(t_infer_total, 2)
    summary["peak_vram_mb"] = peak_vram_mb
    if extra_meta:
        summary.update(extra_meta)
    return summary, per_group_dfs


def flatten_ood_row(summary: Dict) -> Dict:
    """Flatten a unified audit summary dict into one clean tabular record with all Section-7 metrics."""
    ood = summary.get("ood", {})
    cd = summary.get("clean_deg_audit", {}).get("protocols", {})
    up25 = cd.get("upreg_25") or {}
    bal50 = cd.get("balanced_50") or {}
    return {
        "dataset": summary.get("dataset"),
        "split": summary.get("split"),
        "method": summary.get("method"),
        "seed": summary.get("seed"),
        "strict_ood": summary.get("strict_ood"),
        "n_groups": ood.get("n_groups"),
        "r2_all": ood.get("r2score"),
        "r2_all_raw": ood.get("r2score_raw"),
        "r2_de50": ood.get("r2score_de"),
        "r2_de50_raw": ood.get("r2score_de_raw"),
        "r2_de100": ood.get("r2score_de100"),
        "pcc_de50": ood.get("pearson_de"),
        "mse_de50": ood.get("mse_de"),
        "pr_delta_de50": ood.get("pearson_delta_de"),
        "sp_delta_de50": ood.get("spearman_delta_de"),
        "sign_acc_de50": ood.get("sign_acc_de"),
        "sinkhorn_de50": ood.get("sinkhorn_de"),
        "energy_de50": ood.get("energy_de"),
        "sc_var": ood.get("var_ratio_all_med"),
        "sc_var_de": ood.get("var_ratio_de_med"),
        "up25_pr_delta": up25.get("p_d_de"),
        "bal50_pr_delta": bal50.get("p_d_de"),
        "cov_frob_err_de": ood.get("cov_frob_err_de"),
        "gene_corr_mae_de": ood.get("gene_corr_mae_de"),
        "train_sec": summary.get("train_elapsed_sec"),
        "infer_sec": summary.get("infer_elapsed_sec"),
        "n_params": summary.get("n_params"),
        "peak_vram_mb": summary.get("peak_vram_mb"),
    }


def comparison_row(item, pg):
    """Select dual OOD for drug splits without falling back to pooled metrics."""
    regime = "all_ood"
    if "drugs" in item["split"]:
        regime = "unseen_ct_unseen_drug"
        sub = pg[pg.regime == regime]
        if sub.empty:
            raise ValueError(f"No dual OOD groups in {item['split']}")
        if len(sub) != len(pg):
            ood = dict(item["ood_by_regime"][regime], n_groups=len(sub))
            for metric in ("r2score_raw", "cov_frob_err_de", "gene_corr_mae_de"):
                ood[metric] = float(sub[metric].mean())
            ood["var_ratio_de_med"] = float(sub.var_ratio_de.median())
            protocols = {
                k: (v or {}).get("by_regime", {}).get(regime, {})
                for k, v in item.get("clean_deg_audit", {}).get("protocols", {}).items()
            }
            item = dict(item, ood=ood, clean_deg_audit=dict(protocols=protocols))
    return dict(flatten_ood_row(item), regime=regime)


def save_audit_result(
    summary: Dict, out_json: Path, per_group: Optional[Dict[str, pd.DataFrame]] = None
) -> Dict:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    row = flatten_ood_row(summary)
    if per_group and "ood" in per_group and len(per_group["ood"]) > 0:
        pg_csv = out_json.with_name(f"{out_json.stem}_ood_per_group.csv")
        pg = per_group["ood"].copy()
        if "family" in summary:
            row = comparison_row(summary, pg)
            pg["split_sha256"] = summary["split_info"]["split_sha256"]
            pg["data_seed"] = summary["seed"]
        pg.to_csv(pg_csv, index=False)
    save_json(summary, str(out_json))
    return row
