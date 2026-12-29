"""PRnet SciPlex training recipe with isolated H5AD controls and native Gaussian inference."""

from contextlib import contextmanager
import inspect
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from native import parser, prepare, output, finish, paired_rows
from common import dense_slice
from protocol import condition


class PairedTraining:
    """Same fields as DrugDoseAnnDataset, sliced by batch to avoid densifying the entire H5AD."""

    def __init__(self, ctx, encoder):
        cfg = ctx.cfg
        obs = ctx.adata.obs.iloc[ctx.train]
        treated = obs[cfg.control_key].to_numpy() != 1
        self.target = ctx.train[treated]
        self.source = paired_rows(ctx)[treated]
        self.x = ctx.adata.X
        self.group = obs[cfg.pert_category].astype(str).to_numpy()[treated]
        pairs = list(
            zip(
                obs[cfg.smiles_key].astype(str).to_numpy()[treated],
                obs[cfg.dose_key].to_numpy(dtype=float)[treated],
            )
        )
        doses = np.asarray([v for s, v in pairs])
        if (doses <= 0).any():
            raise ValueError("PRnet requires positive treatment doses")
        keys = sorted(set(pairs))
        ids = {key: i for i, key in enumerate(keys)}
        self.index = torch.tensor([ids[pair] for pair in pairs], dtype=torch.long)
        self.enc = torch.tensor(
            encoder([s for s, v in keys], [v for s, v in keys], comb_num=1), dtype=torch.float32
        )

    def collate(self, pos):
        x = torch.from_numpy(dense_slice(self.x, self.source[pos]))
        y = torch.from_numpy(dense_slice(self.x, self.target[pos]))
        return dict(features=(x, y), label=self.enc[self.index[pos]], cov_drug=self.group[pos].tolist())

    def loader(self, batch_size, seed):
        if batch_size < 2 or len(self.target) % batch_size == 1:
            raise ValueError(
                "PRnet BatchNorm requires at least two cells per batch. Choose another batch size."
            )
        return DataLoader(
            range(len(self.target)),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            collate_fn=self.collate,
        )


@contextmanager
def compatible_scheduler():
    """PyTorch 2.9 dropped the verbose argument used by the upstream trainer."""
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
    if "verbose" in inspect.signature(scheduler).parameters:
        yield
    else:

        def without_verbose(*args, **kwargs):
            kwargs.pop("verbose", None)
            return scheduler(*args, **kwargs)

        with patch.object(torch.optim.lr_scheduler, "ReduceLROnPlateau", without_verbose):
            yield


def main():
    p = parser("prnet")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    # Upstream auto-wraps all visible GPUs and moves its batches to "cuda".
    if torch.cuda.is_available() and (
        torch.cuda.device_count() > 1 or torch.device(args.device).type != "cuda"
    ):
        p.error("Limit CUDA_VISIBLE_DEVICES to one GPU, or hide CUDA for CPU execution")
    ctx = prepare("prnet", args)
    stem = "prnet_guss"
    out = output(ctx, stem)
    from trainer.PRnetTrainer import PRnetTrainer
    from data._utils import Drug_dose_encoder

    pairs = PairedTraining(ctx, Drug_dose_encoder)
    train_loader = pairs.loader(args.batch_size, args.seed)
    # No validation partition exists in this benchmark. Use the same strict
    # training pool for the scheduler monitor and never pass test / OOD to fit.
    monitor = pairs.loader(args.batch_size, args.seed)
    model_args = dict(
        batch_size=args.batch_size,
        comb_num=1,
        split_key=args.split,
        x_dimension=ctx.adata.n_vars,
        hidden_layer_sizes=[128],
        z_dimension=64,
        adaptor_layer_sizes=[128],
        comb_dimension=64,
        drug_dimension=1024,
        dr_rate=0.05,
        n_genes=20,
        loss=["GUSS"],
        obs_key=ctx.cfg.pert_category,
        seed=args.seed,
    )
    training = dict(
        n_epochs=args.epochs, lr=1e-3, weight_decay=1e-8, scheduler_factor=0.5, scheduler_patience=5
    )
    with tempfile.TemporaryDirectory(dir=args.out_dir) as work:
        # train_valid_test appends all dose-zero cells to every partition.
        # Bypass only the upstream loader construction, retaining Trainer.train.
        with patch("trainer.PRnetTrainer.train_valid_test", return_value=(None, None, None)):
            trainer = PRnetTrainer(ctx.adata[ctx.train], model_save_dir=work + "/", **model_args)
        trainer.train_dataloader = train_loader
        trainer.valid_dataloader = monitor
        # The official checkpoint writer unconditionally accesses .module.
        if not isinstance(trainer.modelPGM, torch.nn.DataParallel):
            trainer.modelPGM = torch.nn.DataParallel(trainer.modelPGM)
        start = time.monotonic()
        with compatible_scheduler():
            trainer.train(**training)
        elapsed = time.monotonic() - start
        best = Path(work) / f"{args.split}_best_epoch_all.pt"
        model = trainer.modelPGM.module
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
        model.eval()
    if args.save_ckpt:
        torch.save(
            dict(
                state_dict=model.state_dict(),
                model_options=model_args,
                training=training,
                split_info=ctx.split_info,
            ),
            out.with_suffix(".pt"),
        )
    obs = ctx.adata.obs
    structures = dict(
        zip(obs[ctx.cfg.perturbation_key].astype(str), obs[ctx.cfg.smiles_key].astype(str))
    )

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        # PRnetTrainer.test uses Gaussian samples (including its clamps).
        key, value = condition(drug, dose)
        feature = Drug_dose_encoder([structures[key]], [value], comb_num=1)
        code = torch.as_tensor(feature, dtype=torch.float32, device=ctx.device)
        result = []
        for x in torch.from_numpy(X).split(args.batch_size):
            y = model(x.to(ctx.device), code.expand(len(x), -1), trainer.make_noise(len(x), 10))
            mean, raw_var = y.chunk(2, dim=1)
            std = torch.nn.functional.softplus(raw_var).sqrt()
            dist = torch.distributions.Normal(mean.clamp(1e-3, 1e3), std.clamp(1e-3, 1e3))
            result.append(dist.sample().cpu().numpy())
        return np.concatenate(result)

    finish(
        ctx,
        predict,
        "PRnet (SciPlex, Gaussian)",
        stem,
        model_options=model_args,
        training=training,
        epochs_completed=trainer.epoch + 1,
        monitor="strict train only",
        selection="minimum training monitor MSE",
        pairing=ctx.cfg.pc_cov,
        train_elapsed_sec=elapsed,
        n_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )


if __name__ == "__main__":
    main()
