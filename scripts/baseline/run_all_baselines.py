#!/usr/bin/env python3
"""Unified launcher for CellDrift baselines (CellFlow, scDFM, ChemCPA, Squidiff, CRISP, CellOT + refs).

Automatically dispatches each baseline to its compatible Python environment
(`cellflow` conda env for JAX CellFlow; `concert` conda env for PyTorch baselines
and unified GPU geomloss evaluation) while enforcing the exact same strict zero-shot
splits and unified evaluation protocol.

Examples:
    # Preview commands without running
    python scripts/baseline/run_all_baselines.py --methods cellflow scdfm chemcpa squidiff crisp cellot --splits neurips:split --seeds 1327 --dry-run

    # Run all 6 baselines on neurips:split (seed 1327) on GPU 0
    python scripts/baseline/run_all_baselines.py --gpu 0 --splits neurips:split --seeds 1327

    # Run full 6-split x 3-seed benchmark for selected methods
    python scripts/baseline/run_all_baselines.py --gpu 7 --methods crisp chemcpa cellot
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]

DEFAULT_PYTORCH_PYTHON = "/home/lihx/anaconda3/envs/concert/bin/python"
DEFAULT_CELLFLOW_PYTHON = "/home/lihx/anaconda3/envs/cellflow/bin/python"

ALL_METHODS = ("refs", "crisp", "chemcpa", "cellot", "squidiff", "scdfm", "cellflow")
ALL_SPLITS = (
    "neurips:split",
    "neurips:split2",
    "neurips:split3",
    "sciplex3:split",
    "sciplex3:split2",
    "sciplex3:split3",
)
ALL_SEEDS = (1327, 42, 2025)

METHOD_TO_SCRIPT = {
    "crisp": SCRIPT_DIR / "run_crisp.py",
    "chemcpa": SCRIPT_DIR / "run_chemcpa.py",
    "cellot": SCRIPT_DIR / "run_cellot.py",
    "squidiff": SCRIPT_DIR / "run_squidiff.py",
    "scdfm": SCRIPT_DIR / "run_scdfm.py",
    "cellflow": SCRIPT_DIR / "run_cellflow.py",
}


def parse_args():
    ap = argparse.ArgumentParser(description="Orchestrate unified CellDrift baseline runs.")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(ALL_METHODS),
        choices=list(ALL_METHODS),
        help="Baselines to run.",
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=list(ALL_SPLITS),
        help="Dataset:split pairs (e.g. neurips:split sciplex3:split2).",
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(ALL_SEEDS),
        help="Random seeds (default: 1327 42 2025, matching CellDrift).",
    )
    ap.add_argument("--data-dir", default=None, help="Optional data directory override.")
    ap.add_argument("--out-root", default=str(CELLDRIFT_ROOT / "results" / "baselines"))
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '7').")
    ap.add_argument("--pytorch-python", default=DEFAULT_PYTORCH_PYTHON)
    ap.add_argument("--cellflow-python", default=DEFAULT_CELLFLOW_PYTHON)
    ap.add_argument("--eval-splits", nargs="+", default=["iid", "ood"], choices=["iid", "ood"])
    ap.add_argument("--skip-clean-deg", action="store_true")
    ap.add_argument("--save-per-group", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    ap.add_argument("--continue-on-error", action="store_true", help="Continue remaining runs if one fails.")
    return ap.parse_args()


def build_refs_cmd(args, ds: str, sp: str, seed: int) -> list[str]:
    out_dir = str(Path(args.out_root) / "refs")
    code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(CELLDRIFT_ROOT)!r}); "
        f"sys.path.insert(0, {str(SCRIPT_DIR)!r}); "
        "import scanpy as sc; "
        "from celldrift.data import DATASET_PRESETS; "
        "from common import resolve_data_paths, evaluate_reference_baselines; "
        f"cfg = DATASET_PRESETS[{ds!r}]; "
        f"h5ad, _ = resolve_data_paths({ds!r}, data_dir={args.data_dir!r}); "
        "adata = sc.read_h5ad(h5ad); "
        f"evaluate_reference_baselines(adata, cfg, {sp!r}, Path({out_dir!r}), "
        f"seed={seed}, eval_splits={tuple(args.eval_splits)!r}, run_clean_deg={not args.skip_clean_deg!r})"
    )
    return [args.pytorch_python, "-c", code]


def build_method_cmd(args, method: str, ds: str, sp: str, seed: int) -> list[str]:
    if method == "refs":
        return build_refs_cmd(args, ds, sp, seed)

    py = args.cellflow_python if method == "cellflow" else args.pytorch_python
    script = str(METHOD_TO_SCRIPT[method])
    out_dir = str(Path(args.out_root) / method)

    cmd = [
        py,
        script,
        "--dataset",
        ds,
        "--split",
        sp,
        "--seed",
        str(seed),
        "--out-dir",
        out_dir,
        "--eval-splits",
        *args.eval_splits,
    ]
    if args.data_dir:
        cmd.extend(["--data-dir", args.data_dir])
    if method == "cellflow":
        cmd.extend(["--eval-python", args.pytorch_python])
    if args.skip_clean_deg:
        cmd.append("--skip-clean-deg")
    if args.save_per_group:
        cmd.append("--save-per-group")
    if args.save_ckpt:
        cmd.append("--save-ckpt")
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def main():
    args = parse_args()
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    failures = []
    total = 0
    for sp_spec in args.splits:
        ds, sp = sp_spec.split(":")
        for method in args.methods:
            seeds = [args.seeds[0]] if method == "refs" else args.seeds
            for seed in seeds:
                total += 1
                cmd = build_method_cmd(args, method, ds, sp, seed)
                pretty = " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else "")
                print(f"\n[{total}] >>> {method} | {ds}:{sp} | seed={seed}", flush=True)
                if args.dry_run:
                    print("  CMD:", " ".join(cmd), flush=True)
                    continue
                print("  RUN:", pretty, flush=True)
                res = subprocess.run(cmd, env=env)
                if res.returncode != 0:
                    msg = f"{method} {ds}:{sp} s{seed} (exit={res.returncode})"
                    failures.append(msg)
                    print(f"[ERROR] Failed: {msg}", flush=True)
                    if not args.continue_on_error:
                        sys.exit(res.returncode)

    if failures:
        print("\nCompleted with failures:", failures, flush=True)
        sys.exit(1)
    print(f"\nAll {total} baseline jobs completed successfully.", flush=True)


if __name__ == "__main__":
    main()
