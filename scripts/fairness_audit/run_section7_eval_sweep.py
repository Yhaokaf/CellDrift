#!/usr/bin/env python3
"""Batch runner for Phase 2/3/4 reliability gate evaluations & ablations (resumable, zero-leakage)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate_reliability_gate import evaluate_suite_on_split  # noqa: E402

CACHE_DIR = ROOT / "outputs" / "section7_reliability" / "caches"
OOC_DIR = ROOT / "outputs" / "section7_reliability" / "ooc_calibration"
PRED_DIR = ROOT / "outputs" / "section7_reliability" / "predictions"


def run_one_job(job: Dict) -> Tuple[str, str]:
    import torch
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    out_prefix = Path(job["out_prefix"])
    sum_path = Path(f"{out_prefix}_summary.csv")
    if sum_path.exists() and not job.get("force", False):
        return (out_prefix.name, "SKIP")

    t0 = time.time()
    tdir = Path(job["test_cache"])
    cdir = Path(job["ooc_cal_dir"])
    if not (tdir / "features.parquet").exists() or not (cdir / "calibration_data.parquet").exists():
        return (out_prefix.name, "MISSING_INPUT")

    df_test = pd.read_parquet(tdir / "features.parquet")
    if job.get("filter_p14", False) and "plate_num" in df_test.columns:
        df_test = df_test[df_test["plate_num"] == 14].reset_index(drop=True)
    df_cal = pd.read_parquet(cdir / "calibration_data.parquet")

    vec_npz = dict(np.load(tdir / "vectors.npz")) if (tdir / "vectors.npz").exists() else None
    t_film = dict(np.load(tdir / "internal_film_grid.npz")) if (tdir / "internal_film_grid.npz").exists() else None
    if t_film is not None and job.get("filter_p14", False):
        gi = df_test["group_idx"].to_numpy(dtype=int)
        t_film = {k: (v[gi] if k != "grid_alphas" else v) for k, v in t_film.items()}
    c_film = dict(np.load(cdir / "internal_film_grid.npz")) if (cdir / "internal_film_grid.npz").exists() else None

    df_sum, df_pg, df_perm, cal_info = evaluate_suite_on_split(
        dataset=job["dataset"],
        split_key=job["split"],
        seed=int(job["seed"]),
        df_test=df_test,
        df_cal=df_cal,
        vec_npz=vec_npz,
        test_film_npz=t_film,
        cal_film_npz=c_film,
        ref_tag=job["ref_tag"],
        panel=job["panel"],
        version=job["version"],
        loss_type=job["loss_type"],
        regime_filter=job["regime_filter"],
        n_perm=int(job["n_perm"]),
        compute_vec_metrics=bool(job.get("compute_vec_metrics", True)),
    )
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(f"{out_prefix}_summary.csv", index=False)
    df_pg.to_parquet(f"{out_prefix}_per_group.parquet", index=False)
    df_perm.to_csv(f"{out_prefix}_permutations.csv", index=False)
    with open(f"{out_prefix}_cal_info.json", "w") as f:
        json.dump(cal_info, f, indent=2)
    return (out_prefix.name, f"OK ({time.time() - t0:.1f}s)")


def build_jobs(suite: str, force: bool = False) -> List[Dict]:
    jobs: List[Dict] = []

    def add(ds, sp, sd, cal_sd, ref_tag, panel, version, loss_type, reg, n_perm=1000, filter_p14=False, vec=True, tag_extra=""):
        cdir = OOC_DIR / f"{ds}_{sp}_s{cal_sd}"
        tdir = CACHE_DIR / f"{ds}_{sp}_s{sd}"
        lt = "" if loss_type == "direct_risk" else f"_{loss_type}"
        name = f"{ds}_{sp}_s{sd}_{version}_{ref_tag}_{panel}_{reg}{lt}{tag_extra}"
        jobs.append({
            "dataset": ds,
            "split": sp,
            "seed": sd,
            "test_cache": str(tdir),
            "ooc_cal_dir": str(cdir),
            "out_prefix": str(PRED_DIR / name),
            "ref_tag": ref_tag,
            "panel": panel,
            "version": version,
            "loss_type": loss_type,
            "regime_filter": reg,
            "n_perm": n_perm,
            "filter_p14": filter_p14,
            "compute_vec_metrics": vec,
            "force": force,
        })

    if suite in ("tahoe_rep", "all"):
        # Priority 1: tahoe_rep:split2 (all 3 seeds with seed-matched OOC!)
        for sd in (1327, 42, 2025):
            # Main Version I & II, Ref B & A, both regime_filter=all and unseen_ctx_only
            for reg in ("all", "unseen_ctx_only"):
                add("tahoe_rep", "split2", sd, sd, "refB", "de50", "output_space", "direct_risk", reg, n_perm=1000, filter_p14=True)
                add("tahoe_rep", "split2", sd, sd, "refB", "de50", "internal", "direct_risk", reg, n_perm=500, filter_p14=True, vec=False)
                add("tahoe_rep", "split2", sd, sd, "refA", "de50", "output_space", "direct_risk", reg, n_perm=500, filter_p14=True)
        # Section 8 Loss & Panel Ablations on s1327 (both all & unseen_ctx_only)
        for loss in ("oracle_regression", "energy_weighted_regression", "normalized_excess_risk"):
            add("tahoe_rep", "split2", 1327, 1327, "refB", "de50", "output_space", loss, "all", n_perm=0, filter_p14=True, vec=False)
            add("tahoe_rep", "split2", 1327, 1327, "refB", "de50", "output_space", loss, "unseen_ctx_only", n_perm=0, filter_p14=True, vec=False)
        for panel in ("top500", "all"):
            add("tahoe_rep", "split2", 1327, 1327, "refB", panel, "output_space", "direct_risk", "all", n_perm=0, filter_p14=True, vec=False)
            add("tahoe_rep", "split2", 1327, 1327, "refB", panel, "output_space", "direct_risk", "unseen_ctx_only", n_perm=0, filter_p14=True, vec=False)

    if suite in ("tahoe_rep_locked", "all"):
        # Locked confirmatory split (tahoe_rep:split)
        if (OOC_DIR / "tahoe_rep_split_s1327" / "calibration_data.parquet").exists():
            for reg in ("all", "unseen_ctx_only"):
                add("tahoe_rep", "split", 1327, 1327, "refB", "de50", "output_space", "direct_risk", reg, n_perm=1000, filter_p14=True)
                add("tahoe_rep", "split", 1327, 1327, "refB", "de50", "internal", "direct_risk", reg, n_perm=500, filter_p14=True, vec=False)
                add("tahoe_rep", "split", 1327, 1327, "refA", "de50", "output_space", "direct_risk", reg, n_perm=500, filter_p14=True)

    if suite in ("tahoe_clean3", "all"):
        # Priority 2: 5-fold tahoe_clean3 across all 3 seeds (uses seed-matched OOC if built, else s1327 OOC)
        for sp in ("split", "split2", "split3", "split4", "split5"):
            for sd in (1327, 42, 2025):
                cal_sd = sd if (OOC_DIR / f"tahoe_clean3_{sp}_s{sd}" / "calibration_data.parquet").exists() else 1327
                if not (OOC_DIR / f"tahoe_clean3_{sp}_s{cal_sd}" / "calibration_data.parquet").exists():
                    continue
                for reg in ("unseen_ctx_only", "all"):
                    add("tahoe_clean3", sp, sd, cal_sd, "refB", "de50", "output_space", "direct_risk", reg, n_perm=1000 if sd == 1327 else 300, vec=(sd == 1327))
                    add("tahoe_clean3", sp, sd, cal_sd, "refB", "de50", "internal", "direct_risk", reg, n_perm=300 if sd == 1327 else 0, vec=False)
                    if reg == "unseen_ctx_only":
                        add("tahoe_clean3", sp, sd, cal_sd, "refA", "de50", "output_space", "direct_risk", reg, n_perm=300 if sd == 1327 else 0, vec=(sd == 1327))
            # Section 8 loss & panel ablations on s1327 fold-by-fold
            if (OOC_DIR / f"tahoe_clean3_{sp}_s1327" / "calibration_data.parquet").exists():
                for loss in ("oracle_regression", "energy_weighted_regression", "normalized_excess_risk"):
                    add("tahoe_clean3", sp, 1327, 1327, "refB", "de50", "output_space", loss, "unseen_ctx_only", n_perm=0, vec=False)
                for panel in ("top500", "all"):
                    add("tahoe_clean3", sp, 1327, 1327, "refB", panel, "output_space", "direct_risk", "unseen_ctx_only", n_perm=0, vec=False)

    if suite in ("tahoe_crossplate", "all"):
        # Priority 3: Unseen drugs & dual OOD
        for sp, regs in (("split_newdrug", ("all", "unseen_drug_only")), ("split_dual_f2", ("all", "dual_unseen_only"))):
            for sd in (1327, 42, 2025):
                cal_sd = sd if (OOC_DIR / f"tahoe_crossplate_{sp}_s{sd}" / "calibration_data.parquet").exists() else 1327
                if not (OOC_DIR / f"tahoe_crossplate_{sp}_s{cal_sd}" / "calibration_data.parquet").exists():
                    continue
                for reg in regs:
                    add("tahoe_crossplate", sp, sd, cal_sd, "refB", "de50", "output_space", "direct_risk", reg, n_perm=500 if sd == 1327 else 0, vec=False)
                    add("tahoe_crossplate", sp, sd, cal_sd, "refB", "de50", "internal", "direct_risk", reg, n_perm=0, vec=False)
                    add("tahoe_crossplate", sp, sd, cal_sd, "refA", "de50", "output_space", "direct_risk", reg, n_perm=0, vec=False)

    if suite in ("cross_dataset", "all"):
        # Priority 4: SciPlex3, NeurIPS, GBM
        for ds, splits in (("sciplex3", ("split", "split2", "split3")), ("neurips", ("split", "split2", "split3")), ("gbm", ("split1", "split2", "split3", "split4"))):
            for sp in splits:
                for sd in (1327, 42, 2025):
                    cal_sd = sd if (OOC_DIR / f"{ds}_{sp}_s{sd}" / "calibration_data.parquet").exists() else 1327
                    if not (OOC_DIR / f"{ds}_{sp}_s{cal_sd}" / "calibration_data.parquet").exists():
                        continue
                    for reg in ("unseen_ctx_only", "all"):
                        add(ds, sp, sd, cal_sd, "refB", "de50", "output_space", "direct_risk", reg, n_perm=500 if sd == 1327 else 0, vec=False)
                        if reg == "unseen_ctx_only":
                            add(ds, sp, sd, cal_sd, "refB", "de50", "internal", "direct_risk", reg, n_perm=0, vec=False)
                            add(ds, sp, sd, cal_sd, "refA", "de50", "output_space", "direct_risk", reg, n_perm=0, vec=False)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["tahoe_rep", "tahoe_rep_locked", "tahoe_clean3", "tahoe_crossplate", "cross_dataset", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"

    jobs = build_jobs(args.suite, force=args.force)
    print(f"[eval sweep '{args.suite}'] {len(jobs)} jobs | workers={args.workers}", flush=True)
    if args.workers <= 1:
        for j in jobs:
            name, st = run_one_job(j)
            print(f"  {st:14s} {name}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one_job, j) for j in jobs]
            for f in as_completed(futs):
                name, st = f.result()
                print(f"  {st:14s} {name}", flush=True)


if __name__ == "__main__":
    main()
