"""Train with CellFlow.train and export OOD PC coordinates for scoring."""

from __future__ import annotations

import argparse
from unittest.mock import patch
from protocol import contract, repo_info, RESULTS
import inspect
import os
import subprocess
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

CELLDRIFT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = CELLDRIFT_ROOT / "scripts" / "baseline"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from run_cellflow import (  # noqa: E402
    DATASET_META,
    find_eval_python,
    project_chunks,
    resolve_cellflow_repo,
    resolve_data_paths,
)


def molecular_fingerprints(adata, meta):
    """Use CellFlow's native Morgan implementation in the RDKit-enabled interpreter."""
    from cellflow.preprocessing import _preprocessing as upstream

    name, smiles = meta["perturbation_key"], meta["smiles_key"]
    pairs = adata.obs[[name, smiles]].astype(str).drop_duplicates()
    if pairs[name].duplicated().any():
        raise ValueError("Multiple structures for one drug")
    control = meta["ctrl_drug_name"]
    # Only SMILES are sent to a local subprocess. The JAX environment has
    # no RDKit. Source comes from the same imported CellFlow checkout.
    code = (
        "from __future__ import annotations\nimport json,sys,numpy as np\n"
        + inspect.getsource(upstream._get_fingerprint)
        + "\nprint(json.dumps({s:_get_fingerprint(s).tolist() for s in json.load(sys.stdin)}))"
    )
    molecules = pairs.loc[pairs[name] != control, smiles].unique().tolist()
    packed = subprocess.check_output(
        [find_eval_python(None), "-c", code], text=True, input=json.dumps(molecules)
    )
    vectors = {s: np.asarray(v, dtype=np.float32) for s, v in json.loads(packed).items()}
    reps = {d: vectors[s] for d, s in pairs.itertuples(index=False, name=None) if d != control}
    reps[control] = np.zeros_like(next(iter(vectors.values())))
    return reps


def parse_args():
    ap = argparse.ArgumentParser(description="Train CellFlow using the upstream JAX API.")
    ap.add_argument("--dataset", choices=sorted(DATASET_META.keys()), required=True)
    ap.add_argument("--split", default="split")
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--n-pcs", type=int, default=100)
    ap.add_argument("--pca-max-cells", type=int, default=None)
    ap.add_argument("--ct-rep", choices=["scgpt", "pca"], default="scgpt")
    ap.add_argument(
        "--iterations",
        type=int,
        default=100000,
        help="Micro-steps for CellFlow.train (upstream default MultiSteps accumulates 20 -> 5,000 updates).",
    )
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument(
        "--const-noise",
        type=float,
        default=None,
        help="ConstantNoiseFlow scale in PCA space (default: 0.5 for neurips/gbm, 1.5 for sciplex3/tahoe_plate3).",
    )
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Optional MultiSteps gradient accumulation override (default: upstream 20).",
    )
    ap.add_argument("--out-cache", help="Output .npz cache path.")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Save/resume trained weights (.msgpack) and per-ct prediction chunks on disk.")
    ap.add_argument("--ct-shard", default=None, help="Optional shard k/N (0-indexed) to predict only ct_idx % N == k into resume cache and exit.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--blas-threads", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    if min(args.iterations, args.batch_size, args.n_pcs) < 1:
        raise ValueError("Positive training sizes required")
    if args.grad_accum is not None and args.grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    if args.const_noise is not None and args.const_noise < 0:
        raise ValueError("const_noise must be non-negative")
    out_cache = (
        Path(args.out_cache)
        if args.out_cache
        else RESULTS / "cellflow" / f"cellflow_{args.dataset}_{args.split}_s{args.seed}.npz"
    )
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_cache.with_suffix(".meta.json")
    if out_cache.suffix != ".npz":
        raise ValueError("Expected a .npz cache")
    if (out_cache.exists() or meta_path.exists()) and not args.overwrite:
        raise FileExistsError(out_cache)
    meta = DATASET_META[args.dataset]
    repo_dir = resolve_cellflow_repo(None)
    if repo_dir is None:
        raise FileNotFoundError("Missing local CellFlow repository")
    if (repo_dir / "src").exists():
        sys.path.insert(0, str(repo_dir / "src"))

    import jax
    from flax import serialization
    from cellflow.data import TrainSampler
    from cellflow.model import CellFlow
    from cellflow.preprocessing._pca import centered_pca

    h5ad_path, _ = resolve_data_paths(args.dataset, None, None, None)
    print(f"[CellFlow] Loading {h5ad_path} | jax={jax.devices()[0]}", flush=True)
    adata = sc.read_h5ad(h5ad_path)
    drug_reps = molecular_fingerprints(adata, meta)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    FM_all = np.asarray(adata.obsm[meta["fm_key"]], dtype=np.float32)
    obs = adata.obs

    sp_vals = obs[args.split].astype(str).values
    ctrl_vals = obs[meta["control_key"]].values == 1
    ct_vals = obs[meta["celltype_key"]].astype(str).values
    drug_vals = obs[meta["perturbation_key"]].astype(str).values
    dose_vals = obs[meta["dose_key"]].to_numpy(dtype=np.float64)
    comb_vals = obs[meta["pert_category"]].astype(str).values
    de_genes = adata.uns[meta["degs_key"]]
    var_names = adata.var_names

    train_idx, split_info = contract(adata, meta, args.dataset, args.split, args.seed)
    ood_cts = split_info["held_out"]
    train_mask = np.zeros(len(obs), dtype=bool)
    train_mask[train_idx] = True
    n_leaked = split_info["n_removed"]
    print(
        f"[CellFlow v2 | {args.dataset}:{args.split}] OOD cts={ood_cts} | removed {n_leaked} leaked | train={len(train_idx):,}",
        flush=True,
    )

    blas_lim = args.blas_threads
    for env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env_v = os.environ.get(env_k)
        if env_v and env_v.isdigit():
            blas_lim = min(blas_lim, int(env_v))
    with threadpool_limits(limits=blas_lim):
        rng = np.random.default_rng(args.seed)
        fit_idx = train_idx
        max_cells = args.pca_max_cells
        if max_cells is None and len(fit_idx) * X_csr.shape[1] > 300_000_000:
            # Upstream centered_pca densifies X - X_mean; keep dense workspace well within LAPACK limits.
            max_cells = max(30_000, int(300_000_000 // max(X_csr.shape[1], 1)))
            print(f"[CellFlow] Guarding centered_pca against LAPACK overflow: pca_max_cells={max_cells:,}", flush=True)
        if max_cells and len(fit_idx) > max_cells:
            fit_idx = rng.choice(fit_idx, size=max_cells, replace=False)
        fit = ad.AnnData(X=sp.csr_matrix(X_csr[fit_idx], dtype=np.float32))
        n_pcs = min(args.n_pcs, min(fit.shape) - 1)
        centered_pca(fit, n_comps=n_pcs, keep_centered_data=False, random_state=args.seed)
        pca_mean = np.asarray(fit.varm["X_mean"], dtype=np.float32).ravel()
        loadings_T = np.asarray(fit.varm["PCs"], dtype=np.float32)
        pca_loadings = loadings_T.T
        del fit
        train_pc = project_chunks(X_csr, train_idx, pca_mean, loadings_T)

        ct_reps: Dict[str, np.ndarray] = {}
        for ct in sorted(set(ct_vals.tolist())):
            if ct in ood_cts:
                pos_c = np.where((sp_vals == "ood") & ctrl_vals & (ct_vals == ct))[0]
            else:
                pos_c = np.where(train_mask & ctrl_vals & (ct_vals == ct))[0]
            if len(pos_c) == 0:
                continue
            if args.ct_rep == "scgpt":
                c = FM_all[pos_c].mean(axis=0).astype(np.float32)
                c = c / (np.linalg.norm(c) + 1e-8)
                ct_reps[str(ct)] = c
            else:
                ct_reps[str(ct)] = (
                    project_chunks(X_csr, pos_c, pca_mean, loadings_T)[:, :16]
                    .mean(axis=0)
                    .astype(np.float32)
                )

        train_obs_df = pd.DataFrame(
            {
                "is_control": ctrl_vals[train_idx].astype(bool),
                "drug": drug_vals[train_idx].astype(str),
                "cf_dose": np.where(ctrl_vals[train_idx], 0.0, dose_vals[train_idx]).astype(np.float32),
                "cell_type": ct_vals[train_idx].astype(str),
            },
            index=[f"tr_{i}" for i in range(len(train_idx))],
        )
        valid_tr_cts = set(train_obs_df.loc[train_obs_df["is_control"], "cell_type"].unique()) & set(
            train_obs_df.loc[~train_obs_df["is_control"], "cell_type"].unique()
        )
        keep_tr = train_obs_df["cell_type"].isin(valid_tr_cts).to_numpy()
        if not keep_tr.all():
            raise ValueError("CellFlow cannot silently drop unpaired training cell types")
        train_adata = ad.AnnData(
            X=sp.csr_matrix((int(keep_tr.sum()), 1), dtype=np.float32),
            obs=train_obs_df.loc[keep_tr].copy(),
        )
        train_adata.obsm["X_pca"] = np.ascontiguousarray(train_pc[keep_tr], dtype=np.float32)
        train_drugs = set(drug_vals[train_idx])
        train_adata.uns["drug_embeddings"] = {k: v for k, v in drug_reps.items() if k in train_drugs}
        train_adata.uns["cell_type_embeddings"] = {k: v for k, v in ct_reps.items() if k in valid_tr_cts}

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

        # Follow upstream CellFlow chemical-perturbation / PBMC tutorial settings
        # (500_combosciplex.ipynb & 100_pbmc.ipynb): per-modality [256, 256] MLPs
        # before pooling so 1024-bit Morgan, 1D dose, and 512D scGPT have matched
        # scale, non-zero ConstantNoiseFlow in PCA space, and upstream backbone/optimizer defaults.
        const_noise = (
            args.const_noise
            if args.const_noise is not None
            else (0.5 if args.dataset in ("neurips", "gbm") else 1.5)
        )
        layers_before_pool = {
            k: [{"layer_type": "mlp", "dims": [256, 256], "dropout_rate": 0.0}]
            for k in ("drug", "dose", "cell_type")
        }
        layers_after_pool = [{"layer_type": "mlp", "dims": [256, 256], "dropout_rate": 0.0}]
        model_kwargs = dict(
            seed=args.seed,
            pooling="mean",
            layers_before_pool=layers_before_pool,
            layers_after_pool=layers_after_pool,
            linear_projection_before_concatenation=True,
            probability_path={"constant_noise": const_noise},
            conditioning_kwargs={},
        )
        if args.grad_accum is not None:
            import optax

            base_opt = optax.adam(5e-5)
            model_kwargs["optimizer"] = (
                optax.MultiSteps(base_opt, args.grad_accum) if args.grad_accum > 1 else base_opt
            )
        grad_accum_eff = args.grad_accum if args.grad_accum is not None else 20
        model.prepare_model(**model_kwargs)
        n_params = int(
            sum(int(x.size) for x in jax.tree_util.tree_leaves(model.solver.vf_state_inference.params))
        )
        ckpt_dir = out_cache.parent / f".resume_{out_cache.stem}"
        ckpt_path = out_cache.with_suffix(".msgpack")
        tr_meta_p = ckpt_dir / "train_state.json"

        resumed_weights = False
        if args.resume and ckpt_path.exists() and tr_meta_p.exists():
            st_meta = json.loads(tr_meta_p.read_text())
            if st_meta.get("split_sha256") == split_info["split_sha256"]:
                restored_params = serialization.from_bytes(
                    model.solver.vf_state_inference.params, ckpt_path.read_bytes()
                )
                model.solver.vf_state_inference = model.solver.vf_state_inference.replace(
                    params=restored_params
                )
                model.solver.is_trained = True
                train_elapsed = float(st_meta["train_elapsed_sec"])
                resumed_weights = True
                print(
                    f"[CellFlow v2] Resumed trained weights from {ckpt_path} (train={train_elapsed}s)",
                    flush=True,
                )

        if not resumed_weights:
            t_tr = time.time()
            # The upstream trainer passes default_rng(0) even when prepare_model
            # receives a seed. Change only TrainSampler's input generator.
            sample = TrainSampler.sample
            data_rng = np.random.default_rng(args.seed)

            def sample_seeded(self, rng):
                return sample(self, data_rng)

            with patch.object(TrainSampler, "sample", sample_seeded):
                model.train(num_iterations=args.iterations, batch_size=args.batch_size)
            train_elapsed = round(time.time() - t_tr, 1)

            if args.save_ckpt or args.resume:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path.write_bytes(serialization.to_bytes(model.solver.vf_state_inference.params))
                tr_meta_p.write_text(
                    json.dumps(
                        {
                            "split_sha256": split_info["split_sha256"],
                            "train_elapsed_sec": train_elapsed,
                        }
                    )
                )
                print(f"[CellFlow v2] Saved checkpoint -> {ckpt_path}", flush=True)

        t_pred = time.time()

        cache_arrays: Dict[str, np.ndarray] = {
            "split_info": np.array(json.dumps(split_info)),
            "pca_mean": pca_mean,
            "pca_loadings": pca_loadings,
        }
        index_records = []
        arr_counter = 0
        for sp_name in ("ood",):
            sp_label = sp_name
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
                        "cf_dose": dose,
                    }
                )
                arr_counter += 1

            shard_k, shard_n = None, None
            range_lo, range_hi = None, None
            if args.ct_shard:
                if not args.resume:
                    raise ValueError("--ct-shard requires --resume")
                if ":" in args.ct_shard:
                    lo_s, hi_s = args.ct_shard.split(":")
                    range_lo, range_hi = int(lo_s), int(hi_s)
                else:
                    parts = args.ct_shard.split("/")
                    shard_k, shard_n = int(parts[0]), int(parts[1])

            is_worker = (shard_n is not None) or (range_lo is not None)
            total_cts = len(groups_by_ct)
            for ct_idx, (ct, g_list) in enumerate(sorted(groups_by_ct.items()), 1):
                if shard_n is not None and ((ct_idx - 1) % shard_n != shard_k):
                    continue
                if range_lo is not None and not (range_lo <= ct_idx <= range_hi):
                    continue
                safe_ct = "".join(c if c.isalnum() or c in "-_." else "_" for c in ct)
                ct_cache = ckpt_dir / f"ct_{sp_name}_{safe_ct}.npz"
                if args.resume and ct_cache.exists():
                    if is_worker:
                        continue
                    with np.load(ct_cache, allow_pickle=False) as zf:
                        for gi, g in enumerate(g_list):
                            arr_key = f"pred_{len(index_records)}"
                            cache_arrays[arr_key] = np.asarray(zf[f"g_{gi}"], dtype=np.float32)
                            index_records.append(
                                {
                                    "split": sp_name,
                                    "cell_type": g["cell_type"],
                                    "drug": g["drug"],
                                    "dose": g["dose"],
                                    "array_key": arr_key,
                                }
                            )
                    continue

                src_ad = sources[ct]
                ct_arrays: Dict[str, np.ndarray] = {}
                gi_local = 0
                for offset in range(0, len(g_list), 128):
                    chunk = g_list[offset : offset + 128]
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
                        rng=jax.random.PRNGKey(args.seed),
                    )
                    for g in chunk:
                        arr = np.asarray(preds_dict[g["cond_id"]], dtype=np.float32)
                        ct_arrays[f"g_{gi_local}"] = arr
                        gi_local += 1
                        if not is_worker:
                            arr_key = f"pred_{len(index_records)}"
                            cache_arrays[arr_key] = arr
                            index_records.append(
                                {
                                    "split": sp_name,
                                    "cell_type": g["cell_type"],
                                    "drug": g["drug"],
                                    "dose": g["dose"],
                                    "array_key": arr_key,
                                }
                            )
                if args.resume:
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    tmp_p = ckpt_dir / f".tmp_{os.getpid()}_{sp_name}_{safe_ct}.npz"
                    np.savez(tmp_p, **ct_arrays)
                    tmp_p.replace(ct_cache)
                    print(f"[CellFlow v2] Cached ct {ct_idx}/{total_cts} ({ct})", flush=True)
            if is_worker:
                print(
                    f"[CellFlow v2] Finished shard {args.ct_shard} in {time.time() - t_pred:.1f}s",
                    flush=True,
                )
                return
            print(
                f"[CellFlow v2] Predicted split={sp_name} ({sum(len(v) for v in groups_by_ct.values())} groups) in {time.time() - t_pred:.1f}s",
                flush=True,
            )

        cache_arrays["index_json"] = np.array(json.dumps(index_records))

        pred_elapsed = round(time.time() - t_pred, 1)
        meta_out = {
            "split_info": split_info,
            "upstream": repo_info(repo_dir),
            "drug_rep": "CellFlow Morgan",
            "dose": "raw",
            "n_params": n_params,
            "train_elapsed_sec": train_elapsed,
            "pred_elapsed_sec": pred_elapsed,
            "iterations": args.iterations,
            "grad_accum": grad_accum_eff,
            "effective_updates": args.iterations // grad_accum_eff,
            "batch_size": args.batch_size,
            "const_noise": const_noise,
            "pooling": "mean",
            "n_pcs": n_pcs,
            "ct_rep": args.ct_rep,
            "pca_max_cells": args.pca_max_cells,
        }
        cache_arrays["metadata"] = np.array(json.dumps(meta_out))
        np.savez(out_cache, **cache_arrays)
        meta_path.write_text(json.dumps(meta_out, indent=2))
        print(
            f"[CellFlow v2] Saved cache -> {out_cache} (train={train_elapsed}s, pred={pred_elapsed}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
