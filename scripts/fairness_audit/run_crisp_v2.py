"""CRISP Trainer with upstream recipes and per-control embeddings."""

import json
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

from native import parser, prepare, finish
from predictors import load_crisp, crisp_predictor
from celldrift.data import canonicalize_smiles


def main():
    p = parser("crisp")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--epochs", type=int)
    args = p.parse_args()
    if not args.ckpt and (not torch.cuda.is_available() or torch.device(args.device).type != "cuda"):
        p.error(
            "CRISP Trainer calls CUDA in the upstream IID evaluator. Use a CUDA device for training."
        )
    ctx = prepare("crisp", args)
    from CRISP.trainer import Trainer
    from CRISP.data import drug_to_idx

    adata, cfg = ctx.adata, ctx.cfg
    stem = "crisp_strict_percell"
    out = args.out_dir / f"{stem}_{ctx.suffix}.json"
    if out.exists() and not args.overwrite:
        raise FileExistsError(out)
    recipe = "sci" if (args.dataset == "sciplex3" or args.dataset.startswith("tahoe")) else "nips"
    settings = yaml.safe_load((ctx.repo / f"experiments/configs/{recipe}.yaml").read_text())["training"]
    if args.epochs is not None:
        settings["num_epochs"] = args.epochs
    elapsed = None
    if args.ckpt:
        ae = load_crisp(args.ckpt, ctx.split_info, ctx.device, settings)
        split_rec = json.loads(args.ckpt.with_suffix(".split.json").read_text())
        d2i = split_rec.get("drug_to_idx") or drug_to_idx(
            np.asarray(adata.obs[cfg.perturbation_key].astype(str))
        )[2]
    else:
        keep = adata.obs[args.split].astype(str).to_numpy() != "train"
        keep[ctx.train] = True
        a = adata[keep].copy()
        if sp.issparse(a.X):
            a.X = a.X.toarray().astype(np.float32, copy=False)
        tr = Trainer()
        tr.device = str(ctx.device)
        tr.init_dataset(
            adata_obj=a,
            perturbation_key=cfg.perturbation_key,
            dose_key=cfg.dose_key,
            smiles_key=cfg.smiles_key,
            celltype_key=cfg.celltype_key,
            FM_key=cfg.fm_key,
            control_key=cfg.control_key,
            pc_cov=cfg.pc_cov,
            degs_key=cfg.degs_key,
            pert_category=cfg.pert_category,
            split_ood=True,
            split_key=args.split,
            seed=args.seed,
        )
        ds = tr.datasets["training"]
        if len(ds) != len(ctx.train):
            raise ValueError("Upstream training pool differs from contract")
        _, _, d2i = drug_to_idx(np.asarray(a.obs[cfg.perturbation_key].astype(str)))
        d2i = {str(k): int(v) for k, v in d2i.items()}
        if len(d2i) != ds.num_drugs:
            raise ValueError(f"Drug index count mismatch: {len(d2i)} vs {ds.num_drugs}")
        if len(ds) > 0 and d2i[str(ds.drugs_names[0])] != int(ds.drugs_idx[0]):
            raise ValueError("Drug index alignment mismatch with upstream CRISP dataset")
        df = pd.read_parquet(ctx.parquet)
        if not set(ds.canon_smiles_unique_sorted).issubset(df.index):
            # Normalize labels only. Keep upstream RDKit values unscaled.
            lookup = {canonicalize_smiles(str(k)): k for k in df.index}
            keys = list(dict.fromkeys(ds.canon_smiles_unique_sorted))
            df = df.loc[[k if k in df.index else lookup[k] for k in keys]].copy()
            df.index = keys
        tr.init_drug_embedding(chem_model="rdkit", chem_df=df)
        tr.init_model(seed=args.seed)
        tr.load_train()
        tr.datasets["loader_tr"].sampler.generator = torch.Generator().manual_seed(args.seed)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=args.out_dir) as work:
            tr.train(**settings, save_dir=work, eval_ood=False)
        elapsed = time.monotonic() - start
        ae = tr.autoencoder
        if args.save_ckpt:
            torch.save((ae.state_dict(), ae.init_args, ae.history), out.with_suffix(".pt"))
            out.with_suffix(".split.json").write_text(
                json.dumps(dict(split_info=ctx.split_info, settings=settings, drug_to_idx=d2i))
            )
        del ds, tr, a
    predict = crisp_predictor(ae, d2i, ctx.device)
    finish(
        ctx,
        predict,
        "CRISP (Trainer, per-cell FM)",
        stem,
        recipe=recipe,
        training=settings,
        inference_fm="per_cell",
        train_elapsed_sec=elapsed,
        n_params=sum(v.numel() for v in ae.parameters() if v.requires_grad),
    )


if __name__ == "__main__":
    main()
