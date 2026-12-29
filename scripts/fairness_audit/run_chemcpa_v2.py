"""chemCPA upstream Lightning training and decoder mean with aligned H5AD rows."""

from predictors import chem_predictor
from contextlib import ExitStack
from unittest.mock import patch
from functools import partial
import time
import pandas as pd
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from native import parser, prepare, finish
from common import dense_slice


class Rows(Dataset):
    def __init__(self, ctx):
        self.x = ctx.adata.X
        self.rows = ctx.train
        obs = ctx.adata.obs.iloc[self.rows]
        self.drugs = torch.tensor(
            [ctx.d2i[d] for d in obs[ctx.cfg.perturbation_key].astype(str)], dtype=torch.long
        )
        self.doses = torch.tensor(obs[ctx.cfg.dose_key].to_numpy(dtype=np.float32))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return i

    def collate(self, positions):
        x = dense_slice(self.x, self.rows[positions])
        # Slot 3 is the unused DEG field in the upstream indexed-drug batch.
        return (
            torch.from_numpy(x),
            self.drugs[positions],
            self.doses[positions],
            torch.empty(len(positions), 0),
        )


def main():
    p = parser("chemcpa")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--pred-batch-size", type=int, default=512)
    args = p.parse_args()
    ctx = prepare("chemcpa", args)
    import lightning as L
    from chemCPA.lightning_module import ChemCPA
    from chemCPA.model import ComPert
    from chemCPA.embedding import get_chemical_representation
    from celldrift.data import build_drug_vocab, canonicalize_smiles

    def defaults(name):
        return yaml.safe_load((ctx.repo / "config" / name / "default.yaml").read_text())

    hp = defaults("model/hparams")
    extra = defaults("model/additional_params")
    extra["seed"] = args.seed
    if args.batch_size is not None:
        hp["batch_size"] = args.batch_size
    epochs = args.epochs if args.epochs is not None else defaults("training")["num_epochs"]
    out = args.out_dir / f"chemcpa_v2_mean_{ctx.suffix}.json"
    if out.exists() and not args.overwrite:
        raise FileExistsError(out)

    # Align the supplied parquet index in canonical drug order. Do not let
    # upstream silently substitute zero descriptors for missing molecules.
    cfg = ctx.cfg
    obs = ctx.adata.obs
    drugs, ctx.d2i = build_drug_vocab(obs[cfg.perturbation_key].values)
    smi = dict(zip(obs[cfg.perturbation_key].astype(str), obs[cfg.smiles_key].astype(str)))
    keys = pd.read_parquet(ctx.parquet).index
    lookup = {canonicalize_smiles(str(k)): k for k in keys}

    def key(d):
        raw = smi[d]
        canon = canonicalize_smiles(raw)
        return canon if canon in keys else raw if raw in keys else lookup[canon]

    dataset_config = dict(
        num_covariates=[0],
        num_genes=ctx.adata.n_vars,
        num_drugs=len(drugs),
        use_drugs_idx=True,
        canon_smiles_unique_sorted=[key(d) for d in drugs],
    )
    config = dict(
        model=dict(
            hparams=hp,
            additional_params=extra,
            append_ae_layer=False,
            embedding=dict(datapath=str(ctx.parquet), model="rdkit"),
        ),
        training=dict(run_eval_r2=False),
    )
    # Both upstream constructors hard-code "cuda". Only CPU requires a device adapter.
    with ExitStack() as stack:
        if ctx.device.type == "cpu":
            stack.enter_context(
                patch(
                    "chemCPA.lightning_module.get_chemical_representation",
                    partial(get_chemical_representation, device="cpu"),
                )
            )

            def cpu_model(**kwargs):
                kwargs["device"] = "cpu"
                return ComPert(**kwargs)

            stack.enter_context(patch("chemCPA.lightning_module.ComPert", cpu_model))
        module = ChemCPA(config, dataset_config)
    train = Rows(ctx)
    loader = DataLoader(
        train,
        batch_size=hp["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=train.collate,
    )
    gpu = ctx.device.type == "cuda"
    trainer = L.Trainer(
        accelerator="gpu" if gpu else "cpu",
        devices=[torch.cuda.current_device()] if gpu else 1,
        max_epochs=epochs,
        enable_checkpointing=False,
        logger=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    start = time.monotonic()
    trainer.fit(module, train_dataloaders=loader)
    elapsed = time.monotonic() - start
    model = module.model.to(ctx.device).eval()
    if args.save_ckpt:
        torch.save(
            dict(
                state_dict=model.state_dict(),
                hparams=hp,
                drug_to_idx=ctx.d2i,
                doser_type=extra["doser_type"],
                decoder_activation=extra["decoder_activation"],
                split_info=ctx.split_info,
                epochs=epochs,
            ),
            out.with_suffix(".pt"),
        )
    predict = chem_predictor(model, ctx.d2i, ctx.device, args.pred_batch_size)
    finish(
        ctx,
        predict,
        "chemCPA (Lightning, decoder mean)",
        "chemcpa_v2_mean",
        train_elapsed_sec=elapsed,
        n_params=sum(v.numel() for v in model.parameters() if v.requires_grad),
        epochs=epochs,
        hparams=hp,
        model_options=extra,
        lightning=L.__version__,
        covariates="disabled for held-out cell types",
        sample_gaussian=False,
    )


if __name__ == "__main__":
    main()
