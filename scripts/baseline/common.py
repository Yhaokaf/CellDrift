"""Shared utilities and unified CellDrift evaluation protocol for all baseline runners.

Guarantees that CellDrift and every baseline (CellFlow, scDFM, ChemCPA, Squidiff,
CRISP, CellOT) are evaluated under the EXACT same:
  1. Datasets & split columns (`neurips` / `sciplex3`; `split`, `split2`, `split3`).
  2. Strict zero-shot training protocol (100% of OOD cell-type control cells removed
     from training, scalers, and PCA bases by default).
  3. Unified metrics via `celldrift.metrics.PerturbationEvaluator` (IID & OOD R2,
     R2_de, MSE_de, Pearson-Delta_de, sign accuracy, shrinkage, SC variance ratio,
     GPU Sinkhorn & Energy distance, per-cell-type & Q1-Q4 specificity breakdowns).
  4. Unified 5-protocol artifact-free biological DEG audit via
     `celldrift.metrics.CleanDEGAuditor` (`official_50`, `official_expr`, `upreg_25`,
     `balanced_50`, `expressed_50`).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

CELLDRIFT_ROOT = Path(__file__).resolve().parents[2]
if str(CELLDRIFT_ROOT) not in sys.path:
    sys.path.insert(0, str(CELLDRIFT_ROOT))

from celldrift.data import (  # noqa: E402
    DATASET_PRESETS,
    DatasetConfig,
    infer_ood_cell_types,
    load_dataset_and_drugs,
)
from celldrift.metrics import (  # noqa: E402
    CleanDEGAuditor,
    PerturbationEvaluator,
)
from celldrift.utils import print_summary_table, save_json, set_seed  # noqa: E402


CONCERT_BASELINE_ROOT = Path("/home/lihx/concert/baseline")
DEFAULT_DATA_DIRS = (
    CELLDRIFT_ROOT / "data",
    CELLDRIFT_ROOT / "data" / "tahoe100m",
    CELLDRIFT_ROOT / "data" / "crisp_extra",
    Path("/home1/lihx/CRISP/data"),
)
DEFAULT_OUT_DIR = CELLDRIFT_ROOT / "results" / "baselines"

REPO_SEARCH_CANDIDATES: Dict[str, Tuple[Path, ...]] = {
    "crisp": (
        CONCERT_BASELINE_ROOT / "CRISP",
        Path("/home1/lihx/CRISP"),
        Path("/home1/lihx/bacdiff/baseline/CRISP"),
        Path("/home/lihx/fm/bacdiff/baseline/CRISP"),
    ),
    "chemcpa": (
        CONCERT_BASELINE_ROOT / "chemCPA",
        Path("/home1/lihx/bacdiff/baseline/chemCPA"),
        Path("/home/lihx/concert_baseline/baseline/chemCPA"),
    ),
    "cellot": (
        CONCERT_BASELINE_ROOT / "cellot",
        Path("/home1/lihx/bacdiff/baseline/cellot"),
        Path("/home/lihx/concert_baseline/baseline/cellot"),
    ),
    "squidiff": (
        CONCERT_BASELINE_ROOT / "Squidiff",
        Path("/home/lihx/fm/bacdiff/baseline/Squidiff"),
        Path("/home1/lihx/bacdiff/baseline/Squidiff"),
        Path("/home/lihx/Squidiff/Squidiff-main"),
    ),
    "cellflow": (
        CONCERT_BASELINE_ROOT / "CellFlow",
        Path("/home1/lihx/bacdiff/baseline/CellFlow"),
        Path("/home/lihx/fm/baseline/CellFlow"),
        Path("/home/lihx/SpaCP/CellFlow"),
    ),
    "scdfm": (
        CONCERT_BASELINE_ROOT / "scDFM",
        Path("/home1/lihx/bacdiff/baseline/scDFM"),
        Path("/home/lihx/fm/bacdiff/baseline/scDFM"),
    ),
}

CONCERT_PYTHON = Path("/home/lihx/anaconda3/envs/concert/bin/python")
CELLFLOW_PYTHON = Path("/home/lihx/anaconda3/envs/cellflow/bin/python")
CRISP_VENV_PYTHON = Path("/home1/lihx/CRISP/.venv/bin/python")


def resolve_repo_dir(name: str, override: Optional[str] = None) -> Path:
    """Resolve the local directory of a baseline repository."""
    if override:
        p = Path(override).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Specified repo dir for '{name}' does not exist: {p}")
        return p
    key = name.lower()
    for cand in REPO_SEARCH_CANDIDATES.get(key, ()):
        if cand.exists():
            return cand.resolve()
    searched = [str(c) for c in REPO_SEARCH_CANDIDATES.get(key, ())]
    raise FileNotFoundError(f"Could not locate repo '{name}'. Searched: {searched}")


def resolve_data_paths(
    dataset: str,
    data_dir: Optional[str] = None,
    h5ad: Optional[str] = None,
    drug_emb: Optional[str] = None,
) -> Tuple[str, str]:
    """Locate dataset .h5ad and aligned RDKit drug-embedding .parquet files."""
    cfg = DATASET_PRESETS[dataset]
    search_dirs: List[Path] = []
    if data_dir:
        search_dirs.append(Path(data_dir).expanduser())
    for d in DEFAULT_DATA_DIRS:
        if d not in search_dirs:
            search_dirs.append(d)

    resolved_h5ad = h5ad
    if resolved_h5ad is None:
        for base in search_dirs:
            for cand in (base / cfg.default_h5ad, base / "downloaded" / cfg.default_h5ad):
                if cand.exists():
                    resolved_h5ad = str(cand)
                    break
            if resolved_h5ad is not None:
                break

    resolved_emb = drug_emb
    if resolved_emb is None:
        for base in search_dirs:
            for cand in (base / "drug_embeddings" / cfg.default_drug_emb, base / cfg.default_drug_emb):
                if cand.exists():
                    resolved_emb = str(cand)
                    break
            if resolved_emb is not None:
                break

    if not resolved_h5ad or not os.path.exists(resolved_h5ad):
        raise FileNotFoundError(
            f"Could not locate {cfg.default_h5ad} for dataset '{dataset}' in {[str(d) for d in search_dirs]}"
        )
    if not resolved_emb or not os.path.exists(resolved_emb):
        raise FileNotFoundError(
            f"Could not locate {cfg.default_drug_emb} for dataset '{dataset}' in {[str(d) for d in search_dirs]}"
        )
    return resolved_h5ad, resolved_emb


def add_common_baseline_args(
    parser: argparse.ArgumentParser,
    default_method_subdir: Optional[str] = None,
) -> argparse.ArgumentParser:
    """Attach standard CLI arguments shared by all baseline runner scripts."""
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True)
    parser.add_argument("--split", default="split", help="AnnData.obs split column (split, split2, split3).")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing h5ad and drug_embeddings/ (defaults to CellDrift/data or /home1/lihx/CRISP/data).",
    )
    parser.add_argument("--h5ad", default=None, help="Explicit path to dataset .h5ad.")
    parser.add_argument("--drug-emb", default=None, help="Explicit path to drug embedding .parquet.")
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR / default_method_subdir) if default_method_subdir else str(DEFAULT_OUT_DIR),
        help="Output directory for unified JSON metrics, per-group CSVs, and checkpoints.",
    )
    parser.add_argument("--repo-dir", default=None, help="Optional override path for baseline source repository.")
    parser.add_argument("--seed", type=int, default=1327)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--allow-ood-ctrl-leak",
        action="store_true",
        help="Disable strict zero-shot filtering and keep official OOD control cells in train (NOT recommended).",
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["iid", "ood"],
        choices=["iid", "ood"],
        help="Splits to evaluate with PerturbationEvaluator.",
    )
    parser.add_argument("--skip-clean-deg", action="store_true", help="Skip 5-protocol CleanDEGAuditor.")
    parser.add_argument("--save-per-group", action="store_true", help="Also save per-group CSV files.")
    parser.add_argument("--save-ckpt", action="store_true", help="Save trained baseline checkpoint.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if output JSON already exists.")
    return parser


def output_json_path(
    out_dir: str | Path,
    method_tag: str,
    dataset: str,
    split: str,
    seed: int,
    strict_ood: bool = True,
) -> Path:
    suffix = "" if strict_ood else "_leaked"
    return Path(out_dir) / f"{method_tag}{suffix}_{dataset}_{split}_s{seed}.json"


def get_strict_train_indices(
    adata,
    cfg: DatasetConfig,
    split_key: str,
    strict_ood: bool = True,
) -> Tuple[np.ndarray, List[str], int]:
    """Return integer row indices for training cells under strict zero-shot filtering.

    When `strict_ood=True`, 100% of cells belonging to OOD cell types (including any
    leaked control cells tagged `split == 'train'` in official resplit files) are
    excluded from training.
    """
    sp_vals = adata.obs[split_key].astype(str).values
    cts = adata.obs[cfg.celltype_key].astype(str).values
    ood_cts = sorted(infer_ood_cell_types(adata, cfg, split_key))
    train_mask = sp_vals == "train"
    leaked_mask = train_mask & np.isin(cts, ood_cts)
    n_leaked = int(leaked_mask.sum())
    if strict_ood:
        train_mask = train_mask & (~leaked_mask)
    train_idx = np.flatnonzero(train_mask)
    print(
        f"[StrictSplit | {cfg.name}:{split_key}] OOD cell types={ood_cts} | "
        f"strict_ood={strict_ood} (removed {n_leaked} leaked train cells) | "
        f"train_cells={len(train_idx):,}",
        flush=True,
    )
    return train_idx, ood_cts, n_leaked


def standardize_drug_embeddings(drug_emb: torch.Tensor) -> torch.Tensor:
    """Standardize RDKit descriptor matrix to zero mean / unit std, clamped to [-5, 5]."""
    x = drug_emb.float()
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp(min=1e-5)
    return ((x - mean) / std).clamp(-5.0, 5.0)


def normalize_dose_log1p(dose: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Smooth monotone log1p dose scaling matching CellDrift."""
    if isinstance(dose, torch.Tensor):
        return torch.log1p(dose.float().clamp(min=0.0))
    return np.log1p(np.maximum(np.asarray(dose, dtype=np.float32), 0.0))


def dense_slice(X, indices: np.ndarray) -> np.ndarray:
    """Extract float32 dense submatrix from sparse or dense AnnData.X."""
    sub = X[indices]
    if sp.issparse(sub):
        return sub.toarray().astype(np.float32)
    return np.asarray(sub, dtype=np.float32)


def build_paired_fm_lookup(
    adata,
    cfg: DatasetConfig,
    split_key: str,
) -> Dict[Tuple[str, str], np.ndarray]:
    """Precompute per-(split_label, cell_type) paired-mean scGPT embeddings for CRISP.

    Matches `eval_fast.py` and `CRISP/data.py` (`pc_cov` mean within each control pool).
    """
    sp_vals = adata.obs[split_key].astype(str).values
    ctrl_vals = adata.obs[cfg.control_key].values == 1
    ct_vals = adata.obs[cfg.celltype_key].astype(str).values
    pc_vals = adata.obs[cfg.pc_cov].astype(str).values
    fm_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)

    lookup: Dict[Tuple[str, str], np.ndarray] = {}
    for split_label, key_name in (("test", "iid"), ("ood", "ood")):
        for ct in np.unique(ct_vals[sp_vals == split_label]):
            pos_c = np.where((sp_vals == split_label) & ctrl_vals & (ct_vals == ct))[0]
            if len(pos_c) < 5:
                continue
            fm_c = fm_all[pos_c].copy()
            fm_paired = fm_c.copy()
            pc_c = pc_vals[pos_c]
            for pc in np.unique(pc_c):
                m = pc_c == pc
                fm_paired[m] = fm_c[m].mean(axis=0)
            lookup[(key_name, str(ct))] = fm_paired
    return lookup


def _audit_key(ct: str, drug: str, dose: float) -> Tuple[str, str, float]:
    return (str(ct), str(drug), round(float(dose), 8))


@torch.no_grad()
def evaluate_baseline_unified(
    adata,
    cfg: DatasetConfig,
    split_key: str,
    predict_fn: Callable[[np.ndarray, np.ndarray, str, float, str], np.ndarray],
    *,
    method_name: str,
    seed: int = 1327,
    strict_ood: bool = True,
    device: str = "cuda",
    eval_splits: Sequence[str] = ("iid", "ood"),
    run_clean_deg: bool = True,
    extra_meta: Optional[Dict] = None,
) -> Tuple[Dict, Dict[str, pd.DataFrame]]:
    """Run the EXACT unified CellDrift PerturbationEvaluator + 5-protocol CleanDEGAuditor.

    To avoid running expensive ODE/DDIM inference twice on OOD groups, this wrapper
    captures compact per-OOD-group summaries (mean, std, and protocol-gene sub-columns
    on the exact `CleanDEGAuditor` cell subsample indices) during the single OOD pass,
    and feeds them directly into unmodified `CleanDEGAuditor.audit_predictor`.
    """
    dev_str = device if torch.cuda.is_available() else "cpu"
    evaluator = PerturbationEvaluator(adata, cfg=cfg, split_key=split_key, device=dev_str)

    auditor: Optional[CleanDEGAuditor] = None
    audit_cache: Dict[Tuple[str, str, float], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sub_idx_cpu: Dict[str, np.ndarray] = {}
    union_genes_by_key: Dict[Tuple[str, str, float], np.ndarray] = {}
    ood_cts_set = set(evaluator.eval_groups["ood"]["ctrl_pools"].keys())

    if run_clean_deg and ("ood" in eval_splits):
        auditor = CleanDEGAuditor(evaluator)
        for ct, pool in auditor.ctrl_gpu.items():
            sub_idx_cpu[ct] = pool["sub_idx"].detach().cpu().numpy()
        for meta in auditor.group_meta:
            g = meta["g"]
            k = _audit_key(meta["ct"], g["drug"], g["dose"])
            all_idx = [arr for arr in meta["p_idxs"].values() if len(arr) > 0]
            union_genes_by_key[k] = np.unique(np.concatenate(all_idx)) if all_idx else np.array([], dtype=np.int64)

    def _wrapped_predict(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        preds = predict_fn(X_c, FM_c, drug, dose, ct)
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        preds = np.asarray(preds, dtype=np.float32)

        if auditor is not None and ct in ood_cts_set:
            k = _audit_key(ct, drug, dose)
            if k in union_genes_by_key and k not in audit_cache:
                sidx = sub_idx_cpu[ct]
                if len(preds) > int(sidx.max()):
                    yp_sub = preds[sidx]
                else:
                    # Fallback if a generator emitted fewer cells than N_ctrl
                    take = np.mod(sidx, len(preds))
                    yp_sub = preds[take]
                mu_p = preds.mean(axis=0).astype(np.float32)
                std_p = yp_sub.std(axis=0).astype(np.float32)
                cols = union_genes_by_key[k]
                sub_cols = yp_sub[:, cols].copy() if len(cols) > 0 else np.zeros((len(yp_sub), 0), dtype=np.float32)
                audit_cache[k] = (mu_p, std_p, cols, sub_cols)
        return preds

    summary, per_group_dfs = evaluator.evaluate(_wrapped_predict, splits=tuple(eval_splits))

    if auditor is not None:
        t_aud = time.time()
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
            # Fallback if group was not seen during evaluate
            X_c = pool["X_full"].detach().cpu().numpy()
            FM_c = pool["FM_full"].detach().cpu().numpy()
            preds = predict_fn(X_c, FM_c, drug, dose, ct)
            Y = torch.from_numpy(np.asarray(preds, dtype=np.float32)).to(aud_dev)
            Yp_sub = Y[pool["sub_idx"]]
            return Y.mean(0).cpu().numpy(), Yp_sub.std(0, unbiased=False).cpu().numpy(), Yp_sub

        summary["clean_deg_audit"] = auditor.audit_predictor(_cached_pred_gpu)
        summary["clean_deg_elapsed_sec"] = round(time.time() - t_aud, 2)

    summary["method"] = method_name
    summary["dataset"] = cfg.name
    summary["split"] = split_key
    summary["seed"] = int(seed)
    summary["strict_ood"] = bool(strict_ood)
    if extra_meta:
        summary.update(extra_meta)

    print_summary_table(f"{method_name} [{cfg.name}_{split_key} | s{seed}]", summary)
    if "clean_deg_audit" in summary:
        p = summary["clean_deg_audit"]["protocols"]
        up = p.get("upreg_25") or {}
        bal = p.get("balanced_50") or {}
        oe = p.get("official_expr") or {}
        print(
            "  CleanDEG | sc_var=%.2f | OffExpr p_d=%.4f | Up25 p_d=%.4f sign=%.2f mse=%.4f | "
            "Bal50 p_d=%.4f sign=%.2f mse=%.4f"
            % (
                summary["clean_deg_audit"]["sc_var_med"],
                oe.get("p_d_de", 0.0),
                up.get("p_d_de", 0.0),
                up.get("sign_acc", 0.0),
                up.get("mse_de", 0.0),
                bal.get("p_d_de", 0.0),
                bal.get("sign_acc", 0.0),
                bal.get("mse_de", 0.0),
            ),
            flush=True,
        )

    return summary, per_group_dfs


def save_baseline_outputs(
    summary: Dict,
    per_group_dfs: Dict[str, pd.DataFrame],
    out_json: Path,
    save_per_group: bool = False,
) -> None:
    """Persist unified summary JSON and optional per-group CSVs."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    save_json(summary, str(out_json))
    if save_per_group:
        stem = out_json.with_suffix("")
        for sp_name, df in per_group_dfs.items():
            df.to_csv(f"{stem}_{sp_name}_per_group.csv", index=False)
    print(f"Saved unified baseline results to {out_json}", flush=True)


def evaluate_reference_baselines(
    adata,
    cfg: DatasetConfig,
    split_key: str,
    out_dir: Path,
    *,
    seed: int = 1327,
    device: str = "cuda",
    eval_splits: Sequence[str] = ("iid", "ood"),
    run_clean_deg: bool = True,
) -> Dict[str, Dict]:
    """Run unified evaluation on No-Change Control, Naive Additive, and Drug-Blind 0.5x."""
    dev_str = device if torch.cuda.is_available() else "cpu"
    base_eval = PerturbationEvaluator(adata, cfg=cfg, split_key=split_key, device=dev_str)
    tr_deltas = base_eval.train_drug_deltas
    add_key = cfg.additive_key

    def pred_ctrl(X_c, FM_c, drug, dose, ct):
        return X_c

    def pred_blind(X_c, FM_c, drug, dose, ct):
        return 0.5 * X_c

    def pred_add(X_c, FM_c, drug, dose, ct):
        k = f"{drug}_{dose}" if add_key == "drug_dose_name" else drug
        d = tr_deltas.get(k, None)
        if d is None:
            return X_c
        return np.maximum(X_c + d[None, :], 0.0).astype(np.float32)

    refs = {
        "no_change_ctrl": ("No-Change Control", pred_ctrl),
        "naive_additive": ("Naive Additive", pred_add),
        "drug_blind_0.5x": ("Drug-Blind 0.5x", pred_blind),
    }
    results = {}
    for tag, (label, fn) in refs.items():
        summary, dfs = evaluate_baseline_unified(
            adata,
            cfg,
            split_key,
            fn,
            method_name=label,
            seed=seed,
            strict_ood=True,
            device=dev_str,
            eval_splits=eval_splits,
            run_clean_deg=run_clean_deg,
        )
        out_path = output_json_path(out_dir, tag, cfg.name, split_key, seed, strict_ood=True)
        save_baseline_outputs(summary, dfs, out_path, save_per_group=False)
        results[tag] = summary
    return results
