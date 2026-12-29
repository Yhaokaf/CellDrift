"""K562 exports from checked native checkpoints and a common split2 cohort."""

import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from native import DATASET_PRESETS, resolve_data_paths
from predictors import load_predictor
from protocol import contract, verify, RESULTS
from run_k562_gsea_screening import (
    DEFAULT_GMT,
    prepare_k562_cohort,
    run_gsea_bundle,
    evaluate_gsea_screening,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["export", "gsea"], required=True)
    p.add_argument("--model-type", choices=["crisp", "chemcpa", "cellflow", "celldrift"])
    p.add_argument("--tag")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--tags", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, default=RESULTS / "specialized" / "k562")
    p.add_argument("--gmt", default=DEFAULT_GMT)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=1327)
    args = p.parse_args()
    if args.mode == "export" and not args.model_type or args.mode == "gsea" and not args.tags:
        p.error("Supply --model-type to export, --tags to score")
    out = args.out_dir / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = DATASET_PRESETS["sciplex3"]
    adata, x, genes, positions, X, FM, treated = prepare_k562_cohort(
        resolve_data_paths(cfg.name)[0], seed=args.seed
    )
    _, info = contract(adata, cfg, cfg.name, "split2", args.seed)
    drugs = sorted(treated)
    common = dict(
        gene_names=np.asarray(genes, dtype=str),
        drugs=np.asarray(drugs, dtype=str),
        X_ctrl=X.astype(np.float16),
        positions=positions,
        split_info=json.dumps(info),
    )
    if args.mode == "export":
        tag = args.tag or args.model_type
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        pred = load_predictor(args.model_type, adata, cfg, info, device, args.ckpt)
        kwargs = {}
        if args.model_type == "cellflow":
            o = adata.obs
            pool = np.flatnonzero(
                (o["split2"] == "ood") & (o[cfg.celltype_key] == "K562") & (o[cfg.control_key] == 1)
            )
            loc = np.searchsorted(pool, positions)
            np.testing.assert_array_equal(pool[loc], positions)
            kwargs["positions"] = loc
        values = {
            f"drug_{i}": pred(X, FM, d, 1.0, "K562", **kwargs).astype(np.float16)
            for i, d in enumerate(drugs)
        }
        np.savez_compressed(out / f"{tag}_k562.npz", **common, **values, model_type=args.model_type)
        return

    # Fresh files prevent stale cached GSEA CSVs or GT from a different selection.
    from common import dense_slice

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        gt = root / "truth.npz"
        np.savez_compressed(
            gt,
            **common,
            **{f"drug_{i}": dense_slice(x, treated[d]).astype(np.float16) for i, d in enumerate(drugs)},
        )

        def score(path, folder):
            return run_gsea_bundle(path, root / folder, args.gmt, workers=args.workers, seed=args.seed)

        scores = {}
        for i, tag in enumerate(args.tags):
            path = out / f"{tag}_k562.npz"
            with np.load(path, allow_pickle=False) as saved:
                verify(info, json.loads(saved["split_info"].item()))
                for key in ("gene_names", "drugs", "positions", "X_ctrl"):
                    np.testing.assert_array_equal(common[key], saved[key])
            scores[tag] = score(path, str(i))
        evaluate_gsea_screening(score(gt, "ground_truth"), scores, out)


if __name__ == "__main__":
    main()
