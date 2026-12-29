#!/usr/bin/env python3
"""CellFlow (OTFM, theislab) baseline runner under the unified CellDrift strict zero-shot protocol.

Must be launched with the `cellflow` conda environment (JAX + Diffrax + CellFlow):
    /home/lihx/anaconda3/envs/cellflow/bin/python \
        scripts/baseline/run_cellflow.py --dataset neurips --split split --seed 1327

How strict zero-shot & unified evaluation are guaranteed:
  1. Removes 100% of OOD cell-type control cells from `train` before fitting PCA and
     training `CellFlow(solver="otfm")` (unless `--allow-ood-ctrl-leak` is explicitly set).
  2. Extracts the exact aligned standardized RDKit molecular descriptor matrix using
     `celldrift.data.load_dataset_and_drugs` via the PyTorch/RDKit environment (cached once).
  3. Provides continuous zero-shot cell-type representations (`--ct-rep scgpt` default:
     L2-normalized control-pool mean `X_scGPT`, matching CellDrift & CRISP; or `--ct-rep pca`:
     16-PC basal control mean) via `sample_covariate_reps` so unseen OOD cell types generalize
     zero-shot without discrete one-hot IDs.
  4. Predicts every IID and OOD evaluation group on the EXACT same control pools as
     `PerturbationEvaluator`, saves a compact lossless `mode="pca"` prediction cache, and
     automatically invokes `scripts/baseline/eval_predictions.py` in the PyTorch/geomloss
     environment so CellFlow is scored by the EXACT same `PerturbationEvaluator` +
     5-protocol `CleanDEGAuditor`.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]

CONCERT_PYTHON = Path("/home/lihx/anaconda3/envs/concert/bin/python")
CRISP_VENV_PYTHON = Path("/home1/lihx/CRISP/.venv/bin/python")

# Mirror DATASET_PRESETS without importing torch/rdkit into the JAX cellflow env
DATASET_META: Dict[str, Dict[str, str]] = {
    "neurips": {
        "control_key": "neg_control",
        "celltype_key": "cell_type",
        "pc_cov": "type_donor",
        "pert_category": "cov_drug_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "DMSO",
        "default_h5ad": "nips_pp_scFM_resplit.h5ad",
        "default_drug_emb": "rdkit2D_embedding_lincs_nips.parquet",
    },
    "sciplex3": {
        "control_key": "control",
        "celltype_key": "cell_type",
        "pc_cov": "cell_type",
        "pert_category": "cov_drug_dose_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "control",
        "default_h5ad": "sciplex3_pp_hvgenes_scFM_resplit.h5ad",
        "default_drug_emb": "embeddings_lincs_sciplex3.parquet",
    },
    "tahoe_plate3": {
        "control_key": "control",
        "celltype_key": "cell_type",
        "pc_cov": "cell_type",
        "pert_category": "cov_drug_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "DMSO",
        "default_h5ad": "tahoe100m_plate3_5khvg_scgpt.h5ad",
        "default_drug_emb": "rdkit2D_embedding_tahoe_plate3.parquet",
    },
    "tahoe_clean3": {
        "control_key": "control",
        "celltype_key": "plate_cell_type",
        "pc_cov": "plate_cell_type",
        "pert_category": "cov_drug_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "DMSO",
        "default_h5ad": "tahoe100m_clean3_5khvg_scgpt.h5ad",
        "default_drug_emb": "rdkit2D_embedding_tahoe5.parquet",
    },
    "tahoe_rep": {
        "control_key": "control",
        "celltype_key": "plate_cell_type",
        "pc_cov": "plate_cell_type",
        "pert_category": "cov_drug_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "DMSO",
        "default_h5ad": "tahoe100m_rep_p6p14_5khvg_scgpt.h5ad",
        "default_drug_emb": "rdkit2D_embedding_tahoe5.parquet",
    },
    "tahoe_crossplate": {
        "control_key": "control",
        "celltype_key": "plate_cell_type",
        "pc_cov": "plate_cell_type",
        "pert_category": "cov_drug_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "DMSO",
        "default_h5ad": "tahoe100m_crossplate_5khvg_scgpt.h5ad",
        "default_drug_emb": "rdkit2D_embedding_tahoe5.parquet",
    },
    "gbm": {
        "control_key": "control",
        "celltype_key": "donor",
        "pc_cov": "donor",
        "pert_category": "donor_drug_name",
        "perturbation_key": "condition",
        "dose_key": "dose_val",
        "smiles_key": "SMILES",
        "degs_key": "rank_genes_groups_cov",
        "fm_key": "X_scGPT",
        "ctrl_drug_name": "DMSO",
        "default_h5ad": "gbm_hvgenes_scFM_resplit_csr32.h5ad",
        "default_drug_emb": "embeddings_lincs_gbm_sci_nips.parquet",
    },
}


def find_eval_python(override: str | None = None) -> str:
    if override:
        return override
    for cand in (CONCERT_PYTHON, CRISP_VENV_PYTHON):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("Could not find PyTorch/geomloss Python interpreter for unified evaluation.")


def resolve_cellflow_repo(override: str | None = None) -> Path | None:
    if override:
        return Path(override).expanduser().resolve()
    for cand in (
        Path("/home/lihx/concert/baseline/CellFlow"),
        Path("/home1/lihx/bacdiff/baseline/CellFlow"),
        Path("/home/lihx/fm/baseline/CellFlow"),
        Path("/home/lihx/SpaCP/CellFlow"),
    ):
        if cand.exists():
            return cand.resolve()
    return None


def resolve_data_paths(dataset: str, data_dir: str | None, h5ad: str | None, drug_emb: str | None) -> Tuple[str, str]:
    meta = DATASET_META[dataset]
    dirs = []
    if data_dir:
        dirs.append(Path(data_dir).expanduser())
    for d in (
        CELLDRIFT_ROOT / "data",
        CELLDRIFT_ROOT / "data" / "tahoe100m",
        CELLDRIFT_ROOT / "data" / "crisp_extra",
        Path("/home1/lihx/CRISP/data"),
    ):
        if d not in dirs:
            dirs.append(d)

    res_h5ad = h5ad
    if res_h5ad is None:
        for base in dirs:
            for c in (base / meta["default_h5ad"], base / "downloaded" / meta["default_h5ad"]):
                if c.exists():
                    res_h5ad = str(c)
                    break
            if res_h5ad:
                break

    res_emb = drug_emb
    if res_emb is None:
        for base in dirs:
            for c in (base / "drug_embeddings" / meta["default_drug_emb"], base / meta["default_drug_emb"]):
                if c.exists():
                    res_emb = str(c)
                    break
            if res_emb:
                break

    if not res_h5ad or not os.path.exists(res_h5ad):
        raise FileNotFoundError(f"Missing h5ad for {dataset} in {[str(d) for d in dirs]}")
    if not res_emb or not os.path.exists(res_emb):
        raise FileNotFoundError(f"Missing drug_emb for {dataset} in {[str(d) for d in dirs]}")
    return res_h5ad, res_emb


def extract_rdkit_dict_via_eval_env(
    eval_python: str,
    h5ad_path: str,
    drug_emb_path: str,
    meta: Dict[str, str],
    cache_path: Path,
) -> Dict[str, np.ndarray]:
    """Use CellDrift's RDKit loader in eval_python once to guarantee identical drug descriptors."""
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        code = (
            "import sys, numpy as np; "
            f"sys.path.insert(0, {str(CELLDRIFT_ROOT)!r}); "
            "from celldrift.data import load_dataset_and_drugs; "
            f"_, d2i, emb = load_dataset_and_drugs({h5ad_path!r}, {drug_emb_path!r}, "
            f"perturbation_key={meta['perturbation_key']!r}, smiles_key={meta['smiles_key']!r}); "
            "e = emb.float(); "
            "e = ((e - e.mean(0, keepdim=True)) / e.std(0, keepdim=True).clamp(min=1e-5)).clamp(-5.0, 5.0).numpy(); "
            "names = np.array([k for k, _ in sorted(d2i.items(), key=lambda kv: kv[1])], dtype=object); "
            f"np.savez({str(cache_path)!r}, names=names, emb=e.astype(np.float32))"
        )
        print(f"[CellFlow] Extracting aligned RDKit descriptors via {eval_python}...", flush=True)
        subprocess.run([eval_python, "-c", code], check=True)

    bundle = np.load(cache_path, allow_pickle=True)
    names = [str(x) for x in bundle["names"]]
    emb = np.asarray(bundle["emb"], dtype=np.float32)
    reps = {name: emb[i] for i, name in enumerate(names)}
    # Ensure control drug has zero perturbation embedding
    ctrl_name = meta["ctrl_drug_name"]
    if ctrl_name in reps:
        reps[ctrl_name] = np.zeros_like(reps[ctrl_name], dtype=np.float32)
    return reps


def dense_slice(X, indices: np.ndarray) -> np.ndarray:
    sub = X[indices]
    return sub.toarray().astype(np.float32) if sp.issparse(sub) else np.asarray(sub, dtype=np.float32)


def project_chunks(X, indices: np.ndarray, mu: np.ndarray, loadings_T: np.ndarray, chunk: int = 8192) -> np.ndarray:
    out = np.empty((len(indices), loadings_T.shape[1]), dtype=np.float32)
    for st in range(0, len(indices), chunk):
        ed = min(st + chunk, len(indices))
        out[st:ed] = (dense_slice(X, indices[st:ed]) - mu[None, :]) @ loadings_T
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="Run CellFlow (OTFM) baseline under unified CellDrift evaluation.")
    ap.add_argument("--dataset", choices=sorted(DATASET_META.keys()), required=True)
    ap.add_argument("--split", default="split")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--h5ad", default=None)
    ap.add_argument("--drug-emb", default=None)
    ap.add_argument("--out-dir", default=str(CELLDRIFT_ROOT / "results" / "baselines" / "cellflow"))
    ap.add_argument("--repo-dir", default=None)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--device", default="cuda", help="Device for PyTorch unified evaluator step.")
    ap.add_argument("--eval-python", default=None, help="PyTorch/geomloss Python for eval_predictions.py.")
    ap.add_argument("--allow-ood-ctrl-leak", action="store_true")
    ap.add_argument("--eval-splits", nargs="+", default=["iid", "ood"], choices=["iid", "ood"])
    ap.add_argument("--skip-clean-deg", action="store_true")
    ap.add_argument("--save-per-group", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--keep-pred-cache", action="store_true", help="Keep intermediate PCA prediction .npz cache.")
    ap.add_argument("--overwrite", action="store_true")

    ap.add_argument("--n-pcs", type=int, default=100, help="Train-only PCA latent dim (default: 100).")
    ap.add_argument("--pca-max-cells", type=int, default=40000)
    ap.add_argument(
        "--ct-rep",
        choices=["scgpt", "pca"],
        default="scgpt",
        help="Zero-shot cell-type representation: 'scgpt' (control mean X_scGPT) or 'pca' (16-PC control mean).",
    )
    ap.add_argument("--iterations", type=int, default=5000, help="CellFlow OTFM training iterations.")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ode-dt", type=float, default=0.05, help="Heun ODE step size at inference (dt=0.05 -> 20 steps).")
    ap.add_argument("--blas-threads", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    meta = DATASET_META[args.dataset]
    strict_ood = not args.allow_ood_ctrl_leak
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if strict_ood else "_leaked"
    out_json = out_dir / f"cellflow{suffix}_{args.dataset}_{args.split}_s{args.seed}.json"
    if out_json.exists() and not args.overwrite:
        print(f"[SKIP] {out_json} already exists (use --overwrite to re-run).", flush=True)
        return

    repo_dir = resolve_cellflow_repo(args.repo_dir)
    if repo_dir is not None and (repo_dir / "src").exists():
        sys.path.insert(0, str(repo_dir / "src"))

    import diffrax
    import jax
    import optax
    from flax import serialization
    from cellflow.data import TrainSampler
    from cellflow.model import CellFlow
    from cellflow.utils import match_linear

    eval_python = find_eval_python(args.eval_python)
    h5ad_path, drug_emb_path = resolve_data_paths(args.dataset, args.data_dir, args.h5ad, args.drug_emb)
    rdkit_cache = out_dir / "_cache" / f"{args.dataset}_rdkit_std.npz"
    drug_reps = extract_rdkit_dict_via_eval_env(eval_python, h5ad_path, drug_emb_path, meta, rdkit_cache)

    t0 = time.time()
    print(f"[CellFlow] Loading {h5ad_path} | jax_device={jax.devices()[0]} | repo={repo_dir}", flush=True)
    adata = sc.read_h5ad(h5ad_path)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    FM_all = np.asarray(adata.obsm[meta["fm_key"]], dtype=np.float32)
    obs = adata.obs

    sp_vals = obs[args.split].astype(str).values
    ctrl_vals = obs[meta["control_key"]].values == 1
    ct_vals = obs[meta["celltype_key"]].astype(str).values
    drug_vals = obs[meta["perturbation_key"]].astype(str).values
    dose_vals = obs[meta["dose_key"]].values.astype(np.float32)
    comb_vals = obs[meta["pert_category"]].astype(str).values
    de_genes = adata.uns[meta["degs_key"]]
    var_names = adata.var_names

    ood_all_cts = set(np.unique(ct_vals[sp_vals == "ood"]).tolist())
    train_trt_cts = set(np.unique(ct_vals[(sp_vals == "train") & (~ctrl_vals)]).tolist())
    ood_cts = sorted(ood_all_cts - train_trt_cts)
    train_mask = sp_vals == "train"
    leaked_mask = train_mask & np.isin(ct_vals, ood_cts)
    n_leaked = int(leaked_mask.sum())
    if strict_ood:
        train_mask = train_mask & (~leaked_mask)
    train_idx = np.flatnonzero(train_mask)
    print(
        f"[CellFlow | {args.dataset}:{args.split}] OOD cts={ood_cts} | strict_ood={strict_ood} "
        f"(removed {n_leaked} leaked train cells) | train_cells={len(train_idx):,}",
        flush=True,
    )

    with threadpool_limits(limits=args.blas_threads):
        # 1. Fit strict train-only PCA
        rng = np.random.default_rng(args.seed)
        fit_idx = train_idx
        if len(fit_idx) > args.pca_max_cells:
            fit_idx = rng.choice(fit_idx, size=args.pca_max_cells, replace=False)
        X_fit = dense_slice(X_csr, fit_idx)
        x_max = float(X_fit.max())
        pca_mean = X_fit.mean(axis=0).astype(np.float32)
        n_pcs = min(args.n_pcs, X_fit.shape[1], len(fit_idx))
        _, _, Vt = randomized_svd(X_fit - pca_mean[None, :], n_components=n_pcs, n_iter=4, random_state=args.seed)
        pca_loadings = Vt.astype(np.float32)  # [K, G]
        loadings_T = pca_loadings.T
        del X_fit
        print(f"[CellFlow] Fitted strict train-only PCA (K={n_pcs}) in {time.time() - t0:.1f}s", flush=True)

        train_pc = project_chunks(X_csr, train_idx, pca_mean, loadings_T)

        # 2. Build zero-shot cell-type representations strictly from control pools
        ct_reps: Dict[str, np.ndarray] = {}
        for ct in sorted(set(ct_vals.tolist())):
            if ct in ood_cts:
                pos_c = np.where((sp_vals == "ood") & ctrl_vals & (ct_vals == ct))[0]
            else:
                pos_c = np.where(train_mask & ctrl_vals & (ct_vals == ct))[0]
                if len(pos_c) < 5:
                    pos_c = np.where((sp_vals == "test") & ctrl_vals & (ct_vals == ct))[0]
            if len(pos_c) == 0:
                continue
            if args.ct_rep == "scgpt":
                c = FM_all[pos_c].mean(axis=0).astype(np.float32)
                c = c / (np.linalg.norm(c) + 1e-8)
                ct_reps[str(ct)] = c
            else:
                c_pc = project_chunks(X_csr, pos_c, pca_mean, loadings_T)[:, :16].mean(axis=0).astype(np.float32)
                ct_reps[str(ct)] = c_pc

        # 3. Build compact CellFlow training AnnData
        train_obs_df = pd.DataFrame(
            {
                "is_control": ctrl_vals[train_idx].astype(bool),
                "drug": drug_vals[train_idx].astype(str),
                "cf_dose": np.where(
                    ctrl_vals[train_idx], 0.0, np.log1p(np.maximum(dose_vals[train_idx], 0.0))
                ).astype(np.float32),
                "cell_type": ct_vals[train_idx].astype(str),
            },
            index=[f"tr_{i}" for i in range(len(train_idx))],
        )
        # Keep only cell types that have both control and treated cells in strict train
        valid_tr_cts = set(train_obs_df.loc[train_obs_df["is_control"], "cell_type"].unique()) & set(
            train_obs_df.loc[~train_obs_df["is_control"], "cell_type"].unique()
        )
        keep_tr = train_obs_df["cell_type"].isin(valid_tr_cts).to_numpy()
        train_adata = ad.AnnData(
            X=sp.csr_matrix((int(keep_tr.sum()), 1), dtype=np.float32),
            obs=train_obs_df.loc[keep_tr].copy(),
        )
        train_adata.obsm["X_pca"] = np.ascontiguousarray(train_pc[keep_tr], dtype=np.float32)
        train_adata.uns["drug_embeddings"] = drug_reps
        train_adata.uns["cell_type_embeddings"] = ct_reps

        model = CellFlow(train_adata, solver="otfm")
        model.prepare_data(
            sample_rep="X_pca",
            control_key="is_control",
            perturbation_covariates={"drug": ("drug",), "dose": ("cf_dose",)},
            perturbation_covariate_reps={"drug": "drug_embeddings"},
            sample_covariates=["cell_type"],
            sample_covariate_reps={"cell_type": "cell_type_embeddings"},
            split_covariates=["cell_type"],
            max_combination_length=1,
        )
        condition_layers = ({"layer_type": "mlp", "dims": [128, 128], "dropout_rate": 0.0},)
        model.prepare_model(
            condition_mode="deterministic",
            pooling="mean",
            layers_before_pool=condition_layers,
            layers_after_pool=condition_layers,
            condition_embedding_dim=64,
            cond_output_dropout=0.1,
            time_freqs=64,
            time_encoder_dims=(256, 256),
            hidden_dims=(512, 512),
            decoder_dims=(512, 512),
            linear_projection_before_concatenation=True,
            probability_path={"constant_noise": 1.5},
            match_fn=partial(match_linear, epsilon=1.0),
            optimizer=optax.chain(optax.clip_by_global_norm(5.0), optax.adam(args.lr)),
            seed=args.seed,
        )

        # 4. Train CellFlow OTFM
        sampler = TrainSampler(data=model.train_data, batch_size=args.batch_size)
        rng_np = np.random.default_rng(args.seed)
        rng_jax = jax.random.PRNGKey(args.seed)
        t_tr = time.time()
        losses: List[float] = []
        for step in range(1, args.iterations + 1):
            rng_jax, key = jax.random.split(rng_jax)
            batch = sampler.sample(rng_np)
            loss = float(model.solver.step_fn(key, batch))
            if not np.isfinite(loss):
                raise RuntimeError(f"Non-finite CellFlow loss at step {step}")
            losses.append(loss)
            if step == 1 or step % 500 == 0 or step == args.iterations:
                print(
                    f"  [CellFlow Step {step:5d}/{args.iterations}] ({time.time() - t_tr:.1f}s) "
                    f"loss={np.mean(losses[-500:]):.5f}",
                    flush=True,
                )
        model.solver.is_trained = True
        train_elapsed = round(time.time() - t_tr, 1)

        if args.save_ckpt:
            ckpt_path = out_json.with_suffix(".msgpack")
            ckpt_path.write_bytes(serialization.to_bytes(model.solver.vf_state_inference.params))
            print(f"[CellFlow] Saved checkpoint to {ckpt_path}", flush=True)

        # 5. Predict on the EXACT same control pools & groups as PerturbationEvaluator
        t_pred = time.time()
        split_label_map = {"iid": "test", "ood": "ood"}
        cache_arrays: Dict[str, np.ndarray] = {
            "mode": np.array("pca"),
            "pca_mean": pca_mean,
            "pca_loadings": pca_loadings,
            "clip_min": np.array(0.0, dtype=np.float32),
            "clip_max": np.array(x_max, dtype=np.float32),
        }
        index_records = []
        arr_counter = 0
        ode_kwargs = {
            "solver": diffrax.Heun(),
            "dt0": args.ode_dt,
            "stepsize_controller": diffrax.ConstantStepSize(),
        }

        for sp_name in args.eval_splits:
            sp_label = split_label_map[sp_name]
            # Build exact control source AnnData per cell type in this split
            sources: Dict[str, ad.AnnData] = {}
            for ct in sorted(set(ct_vals[sp_vals == sp_label].tolist())):
                pos_c = np.where((sp_vals == sp_label) & ctrl_vals & (ct_vals == ct))[0]
                if len(pos_c) < 5:
                    continue
                c_pc = project_chunks(X_csr, pos_c, pca_mean, loadings_T)
                c_obs = pd.DataFrame(
                    {
                        "is_control": np.ones(len(pos_c), dtype=bool),
                        "drug": np.full(len(pos_c), meta["ctrl_drug_name"], dtype=object),
                        "cf_dose": np.zeros(len(pos_c), dtype=np.float32),
                        "cell_type": np.full(len(pos_c), str(ct), dtype=object),
                    },
                    index=[f"{sp_name}_{ct}_c{i}" for i in range(len(pos_c))],
                )
                src_ad = ad.AnnData(X=sp.csr_matrix((len(pos_c), 1), dtype=np.float32), obs=c_obs)
                src_ad.obsm["X_pca"] = np.ascontiguousarray(c_pc, dtype=np.float32)
                src_ad.uns["drug_embeddings"] = drug_reps
                src_ad.uns["cell_type_embeddings"] = ct_reps
                sources[str(ct)] = src_ad

            # Collect exact evaluation groups matching PerturbationEvaluator._prepare_split_groups
            pos_t = np.where((sp_vals == sp_label) & (~ctrl_vals))[0]
            df_t = pd.DataFrame({"comb": comb_vals[pos_t], "pos": pos_t})
            groups_by_ct: Dict[str, List[Dict]] = {}
            for comb, sub in df_t.groupby("comb", observed=True):
                if len(sub) <= 5:
                    continue
                if "dmso" in str(comb).lower() or "control" in str(comb).lower():
                    continue
                if comb not in de_genes:
                    continue
                idx_de = np.where(var_names.isin(np.array(de_genes[comb])))[0]
                if len(idx_de) < 2:
                    continue
                p0 = int(sub["pos"].values[0])
                ct = str(ct_vals[p0])
                if ct not in sources:
                    continue
                drug = str(drug_vals[p0])
                dose = float(dose_vals[p0])
                groups_by_ct.setdefault(ct, []).append(
                    {
                        "cond_id": f"{sp_name}__{arr_counter}__{ct}__{drug}__{dose}",
                        "cell_type": ct,
                        "drug": drug,
                        "dose": dose,
                        "cf_dose": float(np.log1p(max(dose, 0.0))),
                    }
                )
                arr_counter += 1

            # Batch-predict in CellFlow per cell type
            for ct, g_list in sorted(groups_by_ct.items()):
                src_ad = sources[ct]
                for offset in range(0, len(g_list), 32):
                    chunk = g_list[offset : offset + 32]
                    cov_df = pd.DataFrame(
                        {
                            "cond_id": [g["cond_id"] for g in chunk],
                            "is_control": [False] * len(chunk),
                            "drug": [g["drug"] for g in chunk],
                            "cf_dose": [g["cf_dose"] for g in chunk],
                            "cell_type": [g["cell_type"] for g in chunk],
                        }
                    )
                    preds_dict = model.predict(
                        adata=src_ad,
                        covariate_data=cov_df,
                        sample_rep="X_pca",
                        condition_id_key="cond_id",
                        **ode_kwargs,
                    )
                    for g in chunk:
                        arr_key = f"pred_{len(index_records)}"
                        cache_arrays[arr_key] = np.asarray(preds_dict[g["cond_id"]], dtype=np.float32)
                        index_records.append(
                            {
                                "split": sp_name,
                                "cell_type": g["cell_type"],
                                "drug": g["drug"],
                                "dose": g["dose"],
                                "array_key": arr_key,
                            }
                        )
            print(f"[CellFlow] Predicted split={sp_name} ({sum(len(v) for v in groups_by_ct.values())} groups) in {time.time() - t_pred:.1f}s", flush=True)

        cache_arrays["index_json"] = np.array(json.dumps(index_records))
        pred_cache_path = out_dir / "_cache" / f"{out_json.stem}_pred_pca.npz"
        pred_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pred_cache_path, **cache_arrays)
        pred_elapsed = round(time.time() - t_pred, 1)
        print(f"[CellFlow] Saved lossless PCA prediction cache -> {pred_cache_path}", flush=True)

    # 6. Score with the EXACT unified PyTorch/geomloss PerturbationEvaluator + CleanDEGAuditor
    extra_meta = {
        "train_elapsed_sec": train_elapsed,
        "pred_elapsed_sec": pred_elapsed,
        "iterations": args.iterations,
        "n_pcs": n_pcs,
        "ct_rep": args.ct_rep,
        "ode_dt": args.ode_dt,
        "n_leaked_removed": n_leaked if strict_ood else 0,
        "repo_dir": str(repo_dir) if repo_dir else "cellflow-installed",
    }
    eval_cmd = [
        eval_python,
        str(SCRIPT_DIR / "eval_predictions.py"),
        "--cache",
        str(pred_cache_path),
        "--dataset",
        args.dataset,
        "--split",
        args.split,
        "--method",
        f"CellFlow ({args.ct_rep})",
        "--out-json",
        str(out_json),
        "--h5ad",
        h5ad_path,
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--meta-json",
        json.dumps(extra_meta),
        "--eval-splits",
        *args.eval_splits,
    ]
    if not strict_ood:
        eval_cmd.append("--leaked")
    if args.skip_clean_deg:
        eval_cmd.append("--skip-clean-deg")
    if args.save_per_group:
        eval_cmd.append("--save-per-group")

    print(f"[CellFlow] Launching unified evaluator: {' '.join(eval_cmd[:6])} ...", flush=True)
    subprocess.run(eval_cmd, check=True)

    if (not args.keep_pred_cache) and pred_cache_path.exists():
        pred_cache_path.unlink()


if __name__ == "__main__":
    main()
