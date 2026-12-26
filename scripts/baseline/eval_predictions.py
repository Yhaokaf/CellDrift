#!/usr/bin/env python3
"""Standalone unified evaluator for cached baseline predictions (.npz).

Used by cross-environment baselines (notably CellFlow, which runs in the JAX
`cellflow` conda environment without PyTorch/geomloss) so that EVERY baseline
is scored by the EXACT same `celldrift.metrics.PerturbationEvaluator` and
5-protocol `celldrift.metrics.CleanDEGAuditor`.

Supports two compact cache modes stored in a single `.npz` file:
  1. `mode == "pca"`: stores `pca_mean [G]`, `pca_loadings [K, G]`, `clip_min`,
     `clip_max`, and per-group latent predictions `pred_<idx> [N_ctrl, K]`.
     Reconstructs `np.clip(pcs @ pca_loadings + pca_mean, clip_min, clip_max)`
     on the fly per group (lossless float32, ~100x smaller than dense gene cache).
  2. `mode == "gene"`: stores per-group dense predictions `pred_<idx> [N_ctrl, G]`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scanpy as sc

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]
for p in (str(CELLDRIFT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from celldrift.data import DATASET_PRESETS  # noqa: E402
from common import (  # noqa: E402
    evaluate_baseline_unified,
    resolve_data_paths,
    save_baseline_outputs,
)


def _group_key(split_label: str, ct: str, drug: str, dose: float) -> Tuple[str, str, str, float]:
    return (str(split_label), str(ct), str(drug), round(float(dose), 8))


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate cached baseline predictions with unified CellDrift metrics.")
    ap.add_argument("--cache", required=True, help="Path to prediction cache .npz produced by a baseline runner.")
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True)
    ap.add_argument("--split", default="split")
    ap.add_argument("--method", required=True, help="Human-readable method name (e.g., CellFlow).")
    ap.add_argument("--out-json", required=True, help="Output path for unified JSON summary.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--h5ad", default=None)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--strict-ood", action="store_true", default=True)
    ap.add_argument("--leaked", action="store_true", help="Mark run metadata as non-strict (leaked OOD controls).")
    ap.add_argument("--eval-splits", nargs="+", default=["iid", "ood"], choices=["iid", "ood"])
    ap.add_argument("--skip-clean-deg", action="store_true")
    ap.add_argument("--save-per-group", action="store_true")
    ap.add_argument("--meta-json", default=None, help="Optional extra metadata JSON string or file path.")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = DATASET_PRESETS[args.dataset]
    strict_ood = not args.leaked

    h5ad_path, _ = resolve_data_paths(args.dataset, data_dir=args.data_dir, h5ad=args.h5ad)
    adata = sc.read_h5ad(h5ad_path)

    cache = np.load(args.cache, allow_pickle=True)
    mode = str(cache["mode"].item()) if "mode" in cache else "gene"
    index_json = str(cache["index_json"].item())
    index_records = json.loads(index_json)

    # Map (split_name, ct, drug, dose_rounded) -> npz array key
    # Also map (ct, drug, dose_rounded) -> npz array key as fallback when splits have disjoint cell types
    key_map: Dict[Tuple[str, str, str, float], str] = {}
    fallback_map: Dict[Tuple[str, str, float], str] = {}
    for rec in index_records:
        sp_name = str(rec["split"])
        ct = str(rec["cell_type"])
        drug = str(rec["drug"])
        dose = round(float(rec["dose"]), 8)
        arr_key = str(rec["array_key"])
        key_map[(sp_name, ct, drug, dose)] = arr_key
        fallback_map[(ct, drug, dose)] = arr_key

    pca_mean_t = None
    pca_loadings_t = None
    clip_min = float(cache["clip_min"].item()) if "clip_min" in cache else 0.0
    clip_max = float(cache["clip_max"].item()) if "clip_max" in cache else 1e6
    import torch
    eval_dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if mode == "pca":
        pca_mean_t = torch.from_numpy(np.asarray(cache["pca_mean"], dtype=np.float32)).to(eval_dev)
        pca_loadings_t = torch.from_numpy(np.asarray(cache["pca_loadings"], dtype=np.float32)).to(eval_dev)

    # Determine which cell types belong to iid vs ood for exact split disambiguation
    ood_cts = set(adata.obs.loc[adata.obs[args.split].astype(str) == "ood", cfg.celltype_key].astype(str).unique())

    @torch.no_grad()
    def predict_fn(X_c: np.ndarray, FM_c: np.ndarray, drug: str, dose: float, ct: str) -> np.ndarray:
        d_round = round(float(dose), 8)
        sp_guess = "ood" if str(ct) in ood_cts else "iid"
        arr_key = key_map.get((sp_guess, str(ct), str(drug), d_round))
        if arr_key is None:
            arr_key = fallback_map.get((str(ct), str(drug), d_round))
        if arr_key is None:
            raise KeyError(
                f"Prediction cache '{args.cache}' missing group (split={sp_guess}, ct={ct}, drug={drug}, dose={dose})"
            )
        arr = np.asarray(cache[arr_key], dtype=np.float32)
        if mode == "pca":
            arr_t = torch.from_numpy(arr).to(eval_dev)
            recon_t = (arr_t @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(clip_min, clip_max)
            return recon_t.cpu().numpy().astype(np.float32)
        return np.clip(arr, clip_min, clip_max).astype(np.float32)

    extra_meta = {}
    if args.meta_json:
        mp = Path(args.meta_json)
        if mp.exists():
            extra_meta = json.loads(mp.read_text(encoding="utf-8"))
        else:
            extra_meta = json.loads(args.meta_json)

    summary, per_group_dfs = evaluate_baseline_unified(
        adata,
        cfg,
        args.split,
        predict_fn,
        method_name=args.method,
        seed=args.seed,
        strict_ood=strict_ood,
        device=args.device,
        eval_splits=args.eval_splits,
        run_clean_deg=(not args.skip_clean_deg),
        extra_meta=extra_meta,
    )
    save_baseline_outputs(summary, per_group_dfs, Path(args.out_json), save_per_group=args.save_per_group)


if __name__ == "__main__":
    main()
