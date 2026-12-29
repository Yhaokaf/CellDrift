"""Squidiff drug mode with unmodified upstream architecture/diffusion, fast training & DDIM."""

import copy
import time
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.utils.extmath import randomized_svd

from native import parser, prepare, finish, output, paired_rows
from common import dense_slice
from protocol import condition


def encode_drug_doses_safe(
    drugs: np.ndarray,
    doses: np.ndarray,
    smiles: np.ndarray,
    is_ctrl: np.ndarray,
    encoder,
    num_bits: int = 1024,
) -> Tuple[Dict[Tuple[str, float], int], torch.Tensor]:
    """Run upstream Drug_dose_encoder on treated conditions; return zero vectors for controls/dose<=0."""
    structures: Dict[str, str] = {}
    for d, s, c in zip(drugs, smiles, is_ctrl):
        if c:
            continue
        if structures.setdefault(str(d), str(s)) != str(s):
            raise ValueError(f"Multiple structures for {d}")

    keys = sorted(set(map(condition, drugs, doses)))
    ids = {k: i for i, k in enumerate(keys)}
    ctrl_drugs = {str(d) for d, c in zip(drugs, is_ctrl) if c}

    trt_pos = []
    trt_smiles = []
    trt_doses = []
    for idx, (d, v) in enumerate(keys):
        if d in ctrl_drugs or v <= 0.0:
            continue
        if d not in structures:
            raise ValueError(f"Missing SMILES structure for treated drug {d}")
        trt_pos.append(idx)
        trt_smiles.append(structures[d])
        trt_doses.append(v)

    enc = np.zeros((len(keys), num_bits), dtype=np.float32)
    if trt_pos:
        enc_trt = np.asarray(encoder(trt_smiles, trt_doses), dtype=np.float32)
        enc[trt_pos] = enc_trt
    return ids, torch.from_numpy(enc)


def main():
    p = parser("squidiff")
    p.add_argument(
        "--repr",
        choices=["pca", "gene"],
        default="pca",
        help="Representation fed to upstream Squidiff MLPModel (default: train-only 128-PC standardized PCA for speed/VRAM/convergence).",
    )
    p.add_argument("--pca-dim", type=int, default=128)
    p.add_argument("--pca-max-cells", type=int, default=40000)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema-rate", type=float, default=0.9999)
    p.add_argument("--ddim-steps", type=int, default=50, help="Upstream SpacedDiffusion DDIM steps (default: 50).")
    p.add_argument("--eta", type=float, default=0.0, help="Official Squidiff DDIM eta (default: 0.0).")
    p.add_argument("--pred-batch-size", type=int, default=512)
    p.add_argument("--no-ema", action="store_true", help="Evaluate raw final weights instead of EMA weights.")
    args = p.parse_args()
    if min(args.ddim_steps, args.pca_dim) < 1:
        p.error("ddim-steps and pca-dim must be positive")

    ctx = prepare("squidiff", args)
    stem = f"squidiff_{args.repr}_ddim{args.ddim_steps}"
    out = output(ctx, stem)

    from Squidiff.script_util import (
        create_gaussian_diffusion,
        create_model_and_diffusion,
        model_and_diffusion_defaults,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = ctx.device
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    from Squidiff.scrna_datasets import Drug_dose_encoder

    obs, cfg = ctx.adata.obs, ctx.cfg
    drugs = obs[cfg.perturbation_key].astype(str).to_numpy()
    doses = obs[cfg.dose_key].to_numpy(dtype=np.float64)
    smiles = obs[cfg.smiles_key].astype(str).to_numpy()
    is_ctrl = obs[cfg.control_key].to_numpy() == 1
    ids, enc_cpu = encode_drug_doses_safe(drugs, doses, smiles, is_ctrl, Drug_dose_encoder)
    enc = enc_cpu.to(dev)
    feat_ids = torch.tensor([ids[condition(drugs[i], doses[i])] for i in ctx.train], dtype=torch.long)

    X_csr = ctx.adata.X.tocsr() if sp.issparse(ctx.adata.X) else np.asarray(ctx.adata.X, dtype=np.float32)
    rng = np.random.default_rng(args.seed)
    n_genes = ctx.adata.n_vars
    paired = paired_rows(ctx)

    pca_mean = pca_loadings = z_std = None
    if args.repr == "pca":
        fit_idx = (
            rng.choice(ctx.train, size=args.pca_max_cells, replace=False)
            if len(ctx.train) > args.pca_max_cells
            else ctx.train
        )
        X_fit = dense_slice(X_csr, fit_idx)
        x_max = float(X_fit.max())
        pca_mean = X_fit.mean(axis=0).astype(np.float32)
        n_pcs = min(args.pca_dim, n_genes, len(fit_idx))
        _, _, Vt = randomized_svd(
            X_fit - pca_mean[None, :], n_components=n_pcs, n_iter=4, random_state=args.seed
        )
        pca_loadings = Vt.astype(np.float32)
        z_fit = (X_fit - pca_mean[None, :]) @ pca_loadings.T
        z_std = np.maximum(z_fit.std(axis=0), 1e-3).astype(np.float32)
        del X_fit, z_fit

        # Project train & paired controls once into standardized PC space (tiny VRAM footprint)
        Z_tr = np.empty((len(ctx.train), n_pcs), dtype=np.float32)
        Z_ctrl = np.empty((len(ctx.train), n_pcs), dtype=np.float32)
        L_T = pca_loadings.T
        for st in range(0, len(ctx.train), 8192):
            ed = min(st + 8192, len(ctx.train))
            Z_tr[st:ed] = ((dense_slice(X_csr, ctx.train[st:ed]) - pca_mean[None, :]) @ L_T) / z_std[None, :]
            Z_ctrl[st:ed] = ((dense_slice(X_csr, paired[st:ed]) - pca_mean[None, :]) @ L_T) / z_std[None, :]
        X_tr_buf = torch.from_numpy(Z_tr).to(dev)
        X_ctrl_buf = torch.from_numpy(Z_ctrl).to(dev)
        rep_lo = float(max(np.quantile(Z_tr, 0.0005), -12.0))
        rep_hi = float(min(np.quantile(Z_tr, 0.9995), 12.0))
        rep_dim = n_pcs
    else:
        sub = X_csr[ctx.train]
        x_max = float(sub.max()) if sp.issparse(sub) else float(np.max(sub))
        X_tr_buf = X_ctrl_buf = None
        rep_lo, rep_hi = 0.0, x_max
        rep_dim = n_genes

    opts = model_and_diffusion_defaults()
    opts.update(
        gene_size=rep_dim,
        output_dim=rep_dim,
        use_encoder=True,
        use_drug_structure=True,
    )
    model, train_diffusion = create_model_and_diffusion(**opts)
    model.to(dev)
    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    sample_diffusion = create_gaussian_diffusion(
        steps=opts["diffusion_steps"],
        noise_schedule=opts["noise_schedule"],
        timestep_respacing=f"ddim{args.ddim_steps}",
        predict_xstart=opts["predict_xstart"],
        use_encoder=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    n_train = len(ctx.train)
    bs = min(args.batch_size, n_train)
    feat_ids_dev = feat_ids.to(dev)

    # Proper epoch-cycling iterator instead of upstream TrainLoop's per-step next(iter(loader))
    perm = rng.permutation(n_train)
    cursor = 0
    start = time.monotonic()
    model.train()
    for step in range(1, args.steps + 1):
        if cursor + bs > n_train:
            perm = rng.permutation(n_train)
            cursor = 0
        pos = perm[cursor : cursor + bs]
        cursor += bs

        if X_tr_buf is not None:
            pos_t = torch.from_numpy(pos).to(dev)
            x_start = X_tr_buf[pos_t]
            ctrl_feat = X_ctrl_buf[pos_t]
            drug_dose = enc[feat_ids_dev[pos_t]]
        else:
            x_start = torch.from_numpy(dense_slice(X_csr, ctx.train[pos])).to(dev, non_blocking=True)
            ctrl_feat = torch.from_numpy(dense_slice(X_csr, paired[pos])).to(dev, non_blocking=True)
            drug_dose = enc[feat_ids[pos].to(dev)]

        t = torch.randint(0, train_diffusion.num_timesteps, (bs,), device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            terms = train_diffusion.training_losses(
                model,
                x_start,
                t,
                model_kwargs={"drug_dose": drug_dose, "control_feature": ctrl_feat},
            )
            loss = terms["loss"].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Official Squidiff linear LR anneal & EMA update
        lr_now = args.lr * (1.0 - step / args.steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(args.ema_rate).add_(p_cur, alpha=1.0 - args.ema_rate)
            for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b_cur)

        if step == 1 or step % max(1, args.steps // 10) == 0 or step == args.steps:
            print(
                f"  [Squidiff {args.repr} step {step:6d}/{args.steps}] ({time.monotonic() - start:.1f}s) "
                f"loss={loss.item():.5f}",
                flush=True,
            )

    elapsed = time.monotonic() - start
    eval_model = (model if args.no_ema else ema_model).eval()

    if args.save_ckpt:
        payload = dict(
            state_dict=eval_model.state_dict(),
            model_options=opts,
            repr=args.repr,
            ddim_steps=args.ddim_steps,
            eta=args.eta,
            split_info=ctx.split_info,
        )
        if args.repr == "pca":
            payload.update(pca_mean=pca_mean, pca_loadings=pca_loadings, z_std=z_std, x_max=x_max)
        torch.save(payload, out.with_suffix(".pt"))

    pca_mean_t = torch.from_numpy(pca_mean).to(dev) if pca_mean is not None else None
    pca_loadings_t = torch.from_numpy(pca_loadings).to(dev) if pca_loadings is not None else None
    z_std_t = torch.from_numpy(z_std).to(dev) if z_std is not None else None
    loadings_T = pca_loadings.T if pca_loadings is not None else None

    @torch.inference_mode()
    def predict(X, FM, drug, dose, ct):
        vector = enc[ids[condition(drug, dose)]]
        out_chunks = []
        if args.repr == "pca":
            z0 = ((X - pca_mean[None, :]) @ loadings_T) / z_std[None, :]
            for st in range(0, len(z0), args.pred_batch_size):
                ed = min(st + args.pred_batch_size, len(z0))
                src = torch.from_numpy(z0[st:ed]).to(dev)
                z_sem = eval_model.encoder(
                    None, drug_dose=vector.expand(len(src), -1), control_feature=src
                )
                z_samp = sample_diffusion.ddim_sample_loop(
                    eval_model,
                    shape=tuple(src.shape),
                    model_kwargs={"z_mod": z_sem},
                    denoised_fn=lambda x: x.clamp(rep_lo, rep_hi),
                    device=dev,
                    eta=args.eta,
                )
                x_rec = ((z_samp * z_std_t.unsqueeze(0)) @ pca_loadings_t + pca_mean_t.unsqueeze(0)).clamp(
                    0.0, x_max
                )
                out_chunks.append(x_rec.cpu().numpy())
            return np.concatenate(out_chunks).astype(np.float32)

        for st in range(0, len(X), args.pred_batch_size):
            ed = min(st + args.pred_batch_size, len(X))
            src = torch.from_numpy(X[st:ed]).to(dev)
            z_sem = eval_model.encoder(
                None, drug_dose=vector.expand(len(src), -1), control_feature=src
            )
            y = sample_diffusion.ddim_sample_loop(
                eval_model,
                shape=tuple(src.shape),
                model_kwargs={"z_mod": z_sem},
                denoised_fn=lambda x: x.clamp(rep_lo, rep_hi),
                device=dev,
                eta=args.eta,
            )
            out_chunks.append(y.clamp(0.0, x_max).cpu().numpy())
        return np.concatenate(out_chunks).astype(np.float32)

    finish(
        ctx,
        predict,
        f"Squidiff ({args.repr}, DDIM-{args.ddim_steps})",
        stem,
        model_options=opts,
        repr=args.repr,
        pca_dim=args.pca_dim if args.repr == "pca" else None,
        steps=args.steps,
        batch_size=bs,
        ddim_steps=args.ddim_steps,
        eta=args.eta,
        weights="final" if args.no_ema else f"ema_{args.ema_rate}",
        pairing=f"fixed train controls by {cfg.pc_cov}",
        train_elapsed_sec=elapsed,
        n_params=sum(v.numel() for v in model.parameters() if v.requires_grad),
    )


if __name__ == "__main__":
    main()
