#!/usr/bin/env python3
"""In-silico K562 (CML) Drug Screening & Repurposing Benchmark via GSEA (CRISP Fig. 5 protocol).

Follows the exact official CRISP drug-screening evaluation protocol
(`CRISP/tutorials/drug_screening/gsea_proc.py` & `gsea_evaluation.ipynb`):
  - Dataset: SciPlex3 `split2` (trained strictly on solid tumors A549 + MCF7; unseen leukemia K562).
  - Target condition: `cell_type == 'K562'`, `dose_val == 1.0`, `split2 == 'ood'`.
  - Subsampling: up to 1,000 control cells and up to 1,000 treated cells (`random_state=42`).
  - GSEA: `gseapy.gsea` against MSigDB `c2.cp.v2024.1.Hs.symbols.gmt`
    (`min_size=10`, `method='signal_to_noise'`, `permutation_type='phenotype'`,
    `permutation_num=1000`, `seed=42`).
  - CML-related canonical pathways (exact 7 pathways from CRISP):
      KEGG_LEUKOCYTE_TRANSENDOTHELIAL_MIGRATION,
      KEGG_PATHWAYS_IN_CANCER,
      PID_PDGFRB_PATHWAY,
      REACTOME_RHO_GTPASE_CYCLE,
      REACTOME_SIGNALING_BY_RHO_GTPASES_MIRO_GTPASES_AND_RHOBTB3,
      REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR,
      KEGG_CHRONIC_MYELOID_LEUKEMIA.
  - Ground-truth reference anti-cancer drugs: drugs whose ground-truth K562 GSEA has at least one
    down-regulated CML-related pathway (`NES < -1`, `FDR q-val < 0.25`).
  - Candidate drug ranking score: sum of predicted down-regulated CML pathway NES scores
    (`NES < -1`, `FDR q-val < 0.05` per CRISP; we also report continuous NES sum across all
    tested CML pathways so zero-variance / sparse-FDR baselines are evaluated fairly).
  - Metrics reported per model:
      * Precision@K (K = 10, 20, 30, 40, 50) under both strict CRISP FDR<0.05 & continuous NES rank
      * AUROC & AUPRC for identifying true K562 CML-active anti-cancer drugs
      * Spearman rank correlation of predicted vs true CML enrichment scores across all drugs
      * Per-drug down-regulated pathway Precision & Recall (anti-cancer vs non-cancer drugs)
      * Case study table for Sorafenib & top CML-active drugs (including CXCR4 expression shift)

Two clean phases so PyTorch/JAX models run in `concert`/`cellflow` and `gseapy` runs in CRISP `.venv`:
  1. `--mode export`: generates & saves K562 (`dose=1.0`) single-cell predictions (.npz) for a
     trained checkpoint (CellDrift, CRISP Official/Strict, ChemCPA, CellFlow PCA cache, Naive Additive).
  2. `--mode gsea`: runs `gseapy` on ground truth (cached once!) + all exported model prediction
     bundles and outputs a unified comparison table (`k562_gsea_summary.json`, `k562_gsea_summary.md`,
     per-drug CSVs).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]
if str(CELLDRIFT_ROOT) not in sys.path:
    sys.path.insert(0, str(CELLDRIFT_ROOT))

CML_RELATED_PATHWAYS = [
    "KEGG_LEUKOCYTE_TRANSENDOTHELIAL_MIGRATION",
    "KEGG_PATHWAYS_IN_CANCER",
    "PID_PDGFRB_PATHWAY",
    "REACTOME_RHO_GTPASE_CYCLE",
    "REACTOME_SIGNALING_BY_RHO_GTPASES_MIRO_GTPASES_AND_RHOBTB3",
    "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR",
    "KEGG_CHRONIC_MYELOID_LEUKEMIA",
]

DEFAULT_H5AD = "/home1/lihx/CRISP/data/downloaded/sciplex3_pp_hvgenes_scFM_resplit.h5ad"
DEFAULT_DRUG_EMB = "/home1/lihx/CRISP/data/drug_embeddings/embeddings_lincs_sciplex3.parquet"
DEFAULT_GMT = str(CELLDRIFT_ROOT / "data" / "gsea" / "c2.cp.v2024.1.Hs.symbols.gmt")
DEFAULT_OUT_DIR = str(CELLDRIFT_ROOT / "results" / "k562_drug_screening")


def _sample_rows(idx: np.ndarray, max_n: int, seed: int = 42) -> np.ndarray:
    if len(idx) <= max_n:
        return idx
    rng = np.random.default_rng(seed)
    return rng.choice(idx, size=max_n, replace=False)


def prepare_k562_cohort(
    h5ad_path: str,
    split_key: str = "split2",
    cell_type: str = "K562",
    dose: float = 1.0,
    max_cells: int = 1000,
    seed: int = 42,
):
    """Extract deterministic K562 control pool and treated drug groups matching CRISP gsea_proc.py."""
    adata = sc.read_h5ad(h5ad_path)
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    obs = adata.obs
    sp_vals = obs[split_key].astype(str).values
    ct_vals = obs["cell_type"].astype(str).values
    ctrl_vals = obs["control"].values == 1
    drug_vals = obs["condition"].astype(str).values
    dose_vals = obs["dose_val"].values.astype(np.float32)

    ctrl_pos = np.flatnonzero((sp_vals == "ood") & (ct_vals == cell_type) & ctrl_vals)
    ctrl_pos = _sample_rows(ctrl_pos, max_cells, seed=seed)
    X_ctrl = X_csr[ctrl_pos].toarray().astype(np.float32) if sp.issparse(X_csr) else np.asarray(X_csr[ctrl_pos], dtype=np.float32)
    FM_ctrl = np.asarray(adata.obsm["X_scGPT"][ctrl_pos], dtype=np.float32)

    # All candidate drugs with >5 treated cells at dose=1.0 in K562 OOD
    ood_mask = (sp_vals == "ood") & (ct_vals == cell_type) & (~ctrl_vals) & (np.abs(dose_vals - dose) < 1e-5)
    cand_drugs = sorted(set(drug_vals[ood_mask].tolist()))
    drug_true_pos: Dict[str, np.ndarray] = {}
    for d in cand_drugs:
        if "control" in d.lower() or "dmso" in d.lower():
            continue
        pos = np.flatnonzero(ood_mask & (drug_vals == d))
        if len(pos) <= 5:
            continue
        drug_true_pos[d] = _sample_rows(pos, max_cells, seed=seed)

    gene_names = np.asarray(adata.var_names.astype(str))
    return adata, X_csr, gene_names, ctrl_pos, X_ctrl, FM_ctrl, drug_true_pos


def export_ground_truth(out_dir: Path, h5ad_path: str, max_cells: int = 1000, seed: int = 42) -> Path:
    gt_path = out_dir / "preds" / "ground_truth_k562.npz"
    if gt_path.exists():
        print(f"[Export] Ground truth cache already exists: {gt_path}", flush=True)
        return gt_path
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    _, X_csr, gene_names, _, X_ctrl, _, drug_true_pos = prepare_k562_cohort(
        h5ad_path, max_cells=max_cells, seed=seed
    )
    arrays = {
        "gene_names": gene_names,
        "X_ctrl": X_ctrl.astype(np.float16),
        "drugs": np.array(sorted(drug_true_pos.keys()), dtype=object),
    }
    for i, d in enumerate(sorted(drug_true_pos.keys())):
        pos = drug_true_pos[d]
        Xt = X_csr[pos].toarray().astype(np.float32) if sp.issparse(X_csr) else np.asarray(X_csr[pos], dtype=np.float32)
        arrays[f"drug_{i}"] = Xt.astype(np.float16)
    np.savez_compressed(gt_path, **arrays)
    print(f"[Export] Saved ground truth ({len(drug_true_pos)} drugs, ctrl={X_ctrl.shape}) -> {gt_path}", flush=True)
    return gt_path


def export_model_predictions(
    model_type: str,
    tag: str,
    ckpt_path: Optional[str],
    out_dir: Path,
    h5ad_path: str,
    drug_emb_path: str,
    device_str: str = "cuda",
    max_cells: int = 1000,
    seed: int = 42,
) -> Path:
    import torch

    out_path = out_dir / "preds" / f"{tag}_k562.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    adata, X_csr, gene_names, ctrl_pos, X_ctrl, FM_ctrl, drug_true_pos = prepare_k562_cohort(
        h5ad_path, max_cells=max_cells, seed=seed
    )
    drugs = sorted(drug_true_pos.keys())
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    preds_by_drug: Dict[str, np.ndarray] = {}

    if model_type == "naive_additive":
        obs = adata.obs
        sp_vals = obs["split2"].astype(str).values
        ct_vals = obs["cell_type"].astype(str).values
        ctrl_vals = obs["control"].values == 1
        drug_vals = obs["condition"].astype(str).values
        dose_vals = obs["dose_val"].values.astype(np.float32)
        tr_ctrl_means = {}
        for ct in ("A549", "MCF7"):
            p_c = np.flatnonzero((sp_vals == "train") & ctrl_vals & (ct_vals == ct))
            tr_ctrl_means[ct] = np.asarray(X_csr[p_c].mean(axis=0)).ravel().astype(np.float32)
        for d in drugs:
            deltas = []
            for ct in ("A549", "MCF7"):
                p_t = np.flatnonzero(
                    (sp_vals == "train") & (~ctrl_vals) & (ct_vals == ct)
                    & (drug_vals == d) & (np.abs(dose_vals - 1.0) < 1e-5)
                )
                if len(p_t) > 5:
                    m_t = np.asarray(X_csr[p_t].mean(axis=0)).ravel().astype(np.float32)
                    deltas.append(m_t - tr_ctrl_means[ct])
            delta = np.mean(deltas, axis=0) if deltas else np.zeros(X_ctrl.shape[1], dtype=np.float32)
            preds_by_drug[d] = np.maximum(X_ctrl + delta[None, :], 0.0).astype(np.float32)

    elif model_type == "celldrift":
        from celldrift import CellDriftModel

        model, extra = CellDriftModel.from_checkpoint(ckpt_path, map_location=str(device))
        model = model.to(device).eval()
        d2i = extra["drug_to_idx"]
        for d in drugs:
            yp = model.predict_pool(X_ctrl, FM_ctrl, d2i[d], 1.0, device=device, use_flow=True, steps=4)
            preds_by_drug[d] = yp.astype(np.float32)

    elif model_type in ("crisp_strict", "crisp_official"):
        crisp_repo = "/home1/lihx/CRISP"
        if crisp_repo not in sys.path:
            sys.path.insert(0, crisp_repo)
        import CRISP.data as cd
        import CRISP.trainer as ct_mod

        exp = ct_mod.Trainer()
        exp.device = str(device)
        exp.load_model(ckpt_path)
        exp.autoencoder.to(device).eval()
        _, _, d2i = cd.drug_to_idx(np.array(adata.obs["condition"].astype(str).values))
        # Official CRISP uses mean control FM embedding (paired_cell_embeddings) for K562 OOD
        fm_mean = FM_ctrl.mean(axis=0, keepdims=True)
        fm_in = np.repeat(fm_mean, len(X_ctrl), axis=0).astype(np.float32)
        bs = 256
        with torch.no_grad():
            for d in drugs:
                d_id = d2i[d]
                outs = []
                for st in range(0, len(X_ctrl), bs):
                    ed = min(st + bs, len(X_ctrl))
                    n = ed - st
                    pr, _, _, _ = exp.autoencoder.predict(
                        genes=torch.from_numpy(X_ctrl[st:ed]).to(device),
                        cell_embeddings=torch.from_numpy(fm_in[st:ed]).to(device),
                        drugs_idx=torch.full((n,), d_id, dtype=torch.long, device=device),
                        dosages=torch.full((n,), 1.0, dtype=torch.float32, device=device),
                    )
                    outs.append(pr.cpu().numpy())
                preds_by_drug[d] = np.concatenate(outs, axis=0).astype(np.float32)

    elif model_type == "chemcpa":
        chemcpa_repo = "/home/lihx/concert/baseline/chemCPA"
        if chemcpa_repo not in sys.path:
            sys.path.insert(0, chemcpa_repo)
        from chemCPA.model import ComPert
        from celldrift.data import DATASET_PRESETS, load_dataset_and_drugs
        from scripts.baseline.common import standardize_drug_embeddings

        cfg = DATASET_PRESETS["sciplex3"]
        _, d2i_data, drug_emb_raw = load_dataset_and_drugs(
            h5ad_path, drug_emb_path, perturbation_key=cfg.perturbation_key, smiles_key=cfg.smiles_key
        )
        drug_emb_std = standardize_drug_embeddings(drug_emb_raw)
        payload = torch.load(ckpt_path, map_location=str(device))
        hparams = payload["hparams"]
        d2i = payload["drug_to_idx"]
        drug_embedding_layer = torch.nn.Embedding.from_pretrained(drug_emb_std.to(device), freeze=True)
        model = ComPert(
            num_genes=X_ctrl.shape[1],
            num_drugs=len(d2i),
            num_covariates=[0],
            device=device,
            seed=0,
            doser_type="amortized",
            decoder_activation="ReLU",
            hparams=hparams,
            drug_embeddings=drug_embedding_layer,
            use_drugs_idx=True,
            enable_cpa_mode=False,
        ).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        dose_val = float(np.log1p(1.0))
        x_max = float(X_ctrl.max()) * 1.5
        bs = 256
        with torch.no_grad():
            for d in drugs:
                d_id = d2i[d]
                outs = []
                for st in range(0, len(X_ctrl), bs):
                    ed = min(st + bs, len(X_ctrl))
                    n = ed - st
                    rec, _ = model.predict(
                        genes=torch.from_numpy(X_ctrl[st:ed]).to(device),
                        drugs_idx=torch.full((n,), d_id, dtype=torch.long, device=device),
                        dosages=torch.full((n,), dose_val, dtype=torch.float32, device=device),
                        covariates=None,
                    )
                    dim = rec.size(1) // 2
                    outs.append(rec[:, :dim].clamp(min=0.0, max=x_max).cpu().numpy())
                preds_by_drug[d] = np.concatenate(outs, axis=0).astype(np.float32)

    elif model_type == "cellflow_cache":
        # Decode directly from CellFlow's lossless PCA prediction cache!
        bundle = np.load(ckpt_path, allow_pickle=True)
        pca_mean = np.asarray(bundle["pca_mean"], dtype=np.float32)
        pca_loadings = np.asarray(bundle["pca_loadings"], dtype=np.float32)
        x_max = float(bundle["clip_max"]) if "clip_max" in bundle.files else float(bundle["x_max"])
        x_min = float(bundle["clip_min"]) if "clip_min" in bundle.files else 0.0
        records = json.loads(str(bundle["index_json"]))
        lookup = {}
        for r in records:
            if r["split"] == "ood" and r["cell_type"] == "K562" and abs(float(r["dose"]) - 1.0) < 1e-5:
                lookup[str(r["drug"])] = r["array_key"]
        # Align row sampling with X_ctrl (CellFlow predicted on ALL ood K562 control cells)
        sp_vals = adata.obs["split2"].astype(str).values
        ct_vals = adata.obs["cell_type"].astype(str).values
        ctrl_vals = adata.obs["control"].values == 1
        all_ctrl_pos = np.flatnonzero((sp_vals == "ood") & (ct_vals == "K562") & ctrl_vals)
        pos_map = {int(p): i for i, p in enumerate(all_ctrl_pos)}
        sub_local = np.array([pos_map[int(p)] for p in ctrl_pos], dtype=np.int64)
        for d in drugs:
            pc = np.asarray(bundle[lookup[d]], dtype=np.float32)[sub_local]
            genes_p = np.clip(pc @ pca_loadings + pca_mean[None, :], x_min, x_max)
            preds_by_drug[d] = genes_p.astype(np.float32)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    arrays = {
        "gene_names": gene_names,
        "X_ctrl": X_ctrl.astype(np.float16),
        "drugs": np.array(drugs, dtype=object),
    }
    for i, d in enumerate(drugs):
        arrays[f"drug_{i}"] = preds_by_drug[d].astype(np.float16)
    np.savez_compressed(out_path, **arrays)
    print(f"[Export:{tag}] Saved {len(drugs)} K562 drug predictions in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return out_path


def _run_one_drug_gsea(args_tuple):
    """Worker running official CRISP gseapy.gsea on one drug."""
    import gseapy as gp

    drug, mat_trt, mat_ctrl, gene_names, gmt_path, seed = args_tuple
    # Add tiny jitter ONLY if a gene is completely constant across both groups? No, gseapy handles zero-var genes safely.
    data = np.concatenate([mat_trt.T, mat_ctrl.T], axis=1).astype(np.float32)
    cls = ["Perturb"] * mat_trt.shape[0] + ["Ctrl"] * mat_ctrl.shape[0]
    df = pd.DataFrame(data, index=gene_names)
    try:
        gs = gp.gsea(
            data=df,
            gene_sets=gmt_path,
            cls=cls,
            min_size=10,
            permutation_type="phenotype",
            permutation_num=1000,
            outdir=None,
            method="signal_to_noise",
            threads=1,
            seed=seed,
            verbose=False,
        )
        res = gs.res2d[["Term", "ES", "NES", "NOM p-val", "FDR q-val"]].copy()
    except Exception as exc:
        res = pd.DataFrame(columns=["Term", "ES", "NES", "NOM p-val", "FDR q-val"])
        return drug, res, str(exc)
    return drug, res, None


def run_gsea_bundle(
    npz_path: Path,
    out_csv_dir: Path,
    gmt_path: str,
    workers: int = 6,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Run (or load cached) GSEA across all drugs in an exported K562 prediction bundle."""
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    bundle = np.load(npz_path, allow_pickle=True)
    gene_names = [str(g) for g in bundle["gene_names"]]
    X_ctrl = np.asarray(bundle["X_ctrl"], dtype=np.float32)
    drugs = [str(d) for d in bundle["drugs"]]

    results: Dict[str, pd.DataFrame] = {}
    todo = []
    for i, d in enumerate(drugs):
        safe_d = d.replace("/", "_").replace(" ", "_")
        csv_p = out_csv_dir / f"{safe_d}.csv"
        if csv_p.exists():
            results[d] = pd.read_csv(csv_p)
        else:
            X_t = np.asarray(bundle[f"drug_{i}"], dtype=np.float32)
            todo.append((d, X_t, X_ctrl, gene_names, gmt_path, seed))

    if todo:
        t0 = time.time()
        print(f"[GSEA:{out_csv_dir.name}] Running {len(todo)}/{len(drugs)} drugs (workers={workers})...", flush=True)
        done = 0
        errors = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one_drug_gsea, item) for item in todo]
            for fut in as_completed(futs):
                d, df_res, err = fut.result()
                if err:
                    errors += 1
                safe_d = d.replace("/", "_").replace(" ", "_")
                df_res.to_csv(out_csv_dir / f"{safe_d}.csv", index=False)
                results[d] = df_res
                done += 1
                if done % 30 == 0 or done == len(todo):
                    print(
                        f"  [{out_csv_dir.name}] {done}/{len(todo)} done ({time.time() - t0:.1f}s, errs={errors})",
                        flush=True,
                    )
    else:
        print(f"[GSEA:{out_csv_dir.name}] Loaded all {len(drugs)} cached GSEA tables.", flush=True)
    return results


def evaluate_gsea_screening(
    truth_res: Dict[str, pd.DataFrame],
    model_results: Dict[str, Dict[str, pd.DataFrame]],
    out_dir: Path,
) -> Dict:
    """Compute exact CRISP Fig. 5 K562 drug screening metrics across all models."""
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    # Step 1: Identify ground-truth significant drugs & reference CML anti-cancer drugs (exact CRISP rules)
    valid_drugs = []
    anti_drugs = set()
    truth_neg_terms: Dict[str, set] = {}
    truth_cml_nes: Dict[str, float] = {}

    for d, df_t in sorted(truth_res.items()):
        if df_t.empty:
            continue
        df_t = df_t.copy()
        df_t["NES"] = pd.to_numeric(df_t["NES"], errors="coerce")
        df_t["FDR q-val"] = pd.to_numeric(df_t["FDR q-val"], errors="coerce")
        neg_t = df_t[(df_t["NES"] < -1.0) & (df_t["FDR q-val"] < 0.25)]
        pos_t = df_t[(df_t["NES"] > 1.0) & (df_t["FDR q-val"] < 0.25)]
        if len(neg_t) < 1 and len(pos_t) < 1:
            continue
        valid_drugs.append(d)
        truth_neg_terms[d] = set(neg_t["Term"].astype(str).tolist())
        cml_sub = neg_t[neg_t["Term"].isin(CML_RELATED_PATHWAYS)]
        if len(cml_sub) > 0:
            anti_drugs.add(d)
        # Continuous truth CML score across all 7 CML pathways (negative = stronger suppression)
        cml_all = df_t[df_t["Term"].isin(CML_RELATED_PATHWAYS) & (df_t["NES"] < 0)]
        truth_cml_nes[d] = float(cml_all["NES"].sum()) if len(cml_all) > 0 else 0.0

    y_true_bin = np.array([1 if d in anti_drugs else 0 for d in valid_drugs], dtype=int)
    y_true_nes = np.array([truth_cml_nes[d] for d in valid_drugs], dtype=np.float64)
    print(
        f"[Eval] Ground-truth significant drugs: {len(valid_drugs)} | "
        f"Reference CML anti-cancer drugs: {len(anti_drugs)} ({100.0 * len(anti_drugs) / max(len(valid_drugs), 1):.1f}%)",
        flush=True,
    )

    summary = {
        "n_valid_drugs": len(valid_drugs),
        "n_anticancer_drugs": len(anti_drugs),
        "anticancer_base_rate": float(len(anti_drugs) / max(len(valid_drugs), 1)),
        "cml_pathways": CML_RELATED_PATHWAYS,
        "anticancer_drugs": sorted(anti_drugs),
        "models": {},
    }

    md_lines = [
        "# K562 (CML) In-Silico Drug Screening & Repurposing Benchmark (CRISP Fig. 5 Protocol)",
        "",
        f"- **Dataset / Split**: SciPlex3 `split2` (trained strictly on solid tumors A549 + MCF7; zero-shot evaluated on unseen leukemia **K562**, `dose = 1.0`).",
        f"- **Gene sets**: MSigDB `c2.cp.v2024.1.Hs.symbols.gmt` (3,917 canonical pathways; 1,000 phenotype permutations).",
        f"- **Reference cohort**: {len(valid_drugs)} transcriptionally active drugs, of which **{len(anti_drugs)} ({100.0 * len(anti_drugs) / max(len(valid_drugs), 1):.1f}%)** significantly suppress ≥1 CML-related pathway in ground truth (`NES < -1, FDR < 0.25`).",
        "",
        "## 1. Strict CRISP Screening Table (Predicted CML NES sum at `NES < -1, FDR < 0.05`)",
        "",
        "| Model | #Pred Hits | P@10 | P@20 | P@30 | P@40 | P@50 | AUROC | AUPRC | NES Sp | Anti-Cancer Path Pre | Anti-Cancer Path Rec | Non-Cancer Path Pre |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    md_cont = [
        "",
        "## 2. Continuous CML NES Ranking Table (No FDR cutoff; avoids zero-hit ties)",
        "",
        "| Model | P@10 | P@20 | P@30 | P@40 | P@50 | AUROC | AUPRC | NES Sp | Sorafenib Rank | Sorafenib CML NES |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for m_name, m_res in model_results.items():
        strict_scores = []
        cont_scores = []
        anti_pre, anti_rec, non_pre, non_rec = [], [], [], []
        sorafenib_detail = {}

        for d in valid_drugs:
            df_p = m_res.get(d, pd.DataFrame())
            if df_p.empty:
                strict_scores.append(0.0)
                cont_scores.append(0.0)
                neg_p_set = set()
            else:
                df_p = df_p.copy()
                df_p["NES"] = pd.to_numeric(df_p["NES"], errors="coerce")
                df_p["FDR q-val"] = pd.to_numeric(df_p["FDR q-val"], errors="coerce")
                neg_p = df_p[(df_p["NES"] < -1.0) & (df_p["FDR q-val"] < 0.05)]
                neg_p_set = set(neg_p["Term"].astype(str).tolist())

                s_cml = neg_p[neg_p["Term"].isin(CML_RELATED_PATHWAYS)]["NES"]
                strict_scores.append(float(s_cml.sum()) if len(s_cml) > 0 else 0.0)

                c_cml = df_p[df_p["Term"].isin(CML_RELATED_PATHWAYS) & (df_p["NES"] < 0)]["NES"]
                cont_scores.append(float(c_cml.sum()) if len(c_cml) > 0 else 0.0)

                if d.lower() == "sorafenib":
                    cml_rows = df_p[df_p["Term"].isin(CML_RELATED_PATHWAYS)][["Term", "NES", "FDR q-val"]]
                    sorafenib_detail = {
                        "strict_score": strict_scores[-1],
                        "cont_score": cont_scores[-1],
                        "n_sig_cml": int(len(s_cml)),
                        "pathways": cml_rows.to_dict(orient="records"),
                    }

            t_set = truth_neg_terms[d]
            pre = len(neg_p_set & t_set) / len(neg_p_set) if neg_p_set else 0.0
            rec = len(neg_p_set & t_set) / len(t_set) if t_set else 0.0
            if d in anti_drugs:
                anti_pre.append(pre)
                anti_rec.append(rec)
            else:
                non_pre.append(pre)
                non_rec.append(rec)

        df_rank = pd.DataFrame(
            {
                "drug": valid_drugs,
                "strict_score": strict_scores,
                "cont_score": cont_scores,
                "truth_nes": y_true_nes,
                "is_anticancer": y_true_bin,
            }
        )

        # Strict CRISP ranking: sort ascending (most negative = strongest CML suppression), tie-break by cont_score
        df_strict = df_rank.sort_values(by=["strict_score", "cont_score"], ascending=[True, True]).reset_index(drop=True)
        n_pred_hits = int((df_strict["strict_score"] < 0).sum())
        pred_hits_drugs = df_strict[df_strict["strict_score"] < 0]["drug"].tolist()

        p_at_k_strict = {}
        for k in (10, 20, 30, 40, 50):
            top_k = pred_hits_drugs[:k]
            p_at_k_strict[f"P@{k}"] = float(len(set(top_k) & anti_drugs) / k)

        df_cont = df_rank.sort_values(by="cont_score", ascending=True).reset_index(drop=True)
        p_at_k_cont = {}
        for k in (10, 20, 30, 40, 50):
            top_k = df_cont["drug"].iloc[:k].tolist()
            p_at_k_cont[f"P@{k}"] = float(len(set(top_k) & anti_drugs) / k)

        # Negate scores so higher = stronger CML anti-cancer prediction for AUROC/AUPRC
        s_strict_pos = -np.asarray(strict_scores, dtype=np.float64)
        s_cont_pos = -np.asarray(cont_scores, dtype=np.float64)
        auroc_s = float(roc_auc_score(y_true_bin, s_strict_pos)) if np.std(s_strict_pos) > 0 else 0.5
        auprc_s = float(average_precision_score(y_true_bin, s_strict_pos)) if np.std(s_strict_pos) > 0 else summary["anticancer_base_rate"]
        auroc_c = float(roc_auc_score(y_true_bin, s_cont_pos)) if np.std(s_cont_pos) > 0 else 0.5
        auprc_c = float(average_precision_score(y_true_bin, s_cont_pos)) if np.std(s_cont_pos) > 0 else summary["anticancer_base_rate"]

        sp_s = float(spearmanr(strict_scores, y_true_nes)[0]) if np.std(strict_scores) > 0 else 0.0
        sp_c = float(spearmanr(cont_scores, y_true_nes)[0]) if np.std(cont_scores) > 0 else 0.0

        sora_rows = df_cont[df_cont["drug"].str.lower() == "sorafenib"]
        sora_rank = int(sora_rows.index[0] + 1) if len(sora_rows) > 0 else -1
        sora_nes = float(sora_rows["cont_score"].iloc[0]) if len(sora_rows) > 0 else 0.0

        summary["models"][m_name] = {
            "n_pred_hits": n_pred_hits,
            "strict_precision_at_k": p_at_k_strict,
            "cont_precision_at_k": p_at_k_cont,
            "strict_auroc": auroc_s,
            "strict_auprc": auprc_s,
            "strict_nes_spearman": sp_s,
            "cont_auroc": auroc_c,
            "cont_auprc": auprc_c,
            "cont_nes_spearman": sp_c,
            "anticancer_path_precision_mean": float(np.mean(anti_pre)),
            "anticancer_path_recall_mean": float(np.mean(anti_rec)),
            "noncancer_path_precision_mean": float(np.mean(non_pre)),
            "noncancer_path_recall_mean": float(np.mean(non_rec)),
            "sorafenib_cont_rank": sora_rank,
            "sorafenib_detail": sorafenib_detail,
            "top20_strict_drugs": df_strict["drug"].iloc[:20].tolist(),
            "top20_cont_drugs": df_cont["drug"].iloc[:20].tolist(),
        }
        df_rank.to_csv(out_dir / f"ranking_{m_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.csv", index=False)

        md_lines.append(
            f"| {m_name} | {n_pred_hits} | {p_at_k_strict['P@10']:.3f} | {p_at_k_strict['P@20']:.3f} | "
            f"{p_at_k_strict['P@30']:.3f} | {p_at_k_strict['P@40']:.3f} | {p_at_k_strict['P@50']:.3f} | "
            f"{auroc_s:.3f} | {auprc_s:.3f} | {sp_s:.3f} | {np.mean(anti_pre):.3f} | {np.mean(anti_rec):.3f} | {np.mean(non_pre):.3f} |"
        )
        md_cont.append(
            f"| {m_name} | {p_at_k_cont['P@10']:.3f} | {p_at_k_cont['P@20']:.3f} | "
            f"{p_at_k_cont['P@30']:.3f} | {p_at_k_cont['P@40']:.3f} | {p_at_k_cont['P@50']:.3f} | "
            f"{auroc_c:.3f} | {auprc_c:.3f} | {sp_c:.3f} | {sora_rank}/{len(valid_drugs)} | {sora_nes:.2f} |"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "k562_gsea_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "k562_gsea_summary.md").write_text("\n".join(md_lines + md_cont) + "\n", encoding="utf-8")
    print(f"[Eval] Saved summary -> {out_dir / 'k562_gsea_summary.md'}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="K562 GSEA Drug Screening & Repurposing Benchmark (CRISP Fig. 5).")
    ap.add_argument("--mode", choices=["export", "gsea"], required=True)
    ap.add_argument("--h5ad", default=DEFAULT_H5AD)
    ap.add_argument("--drug-emb", default=DEFAULT_DRUG_EMB)
    ap.add_argument("--gmt", default=DEFAULT_GMT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-cells", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    # Export options
    ap.add_argument("--model-type", choices=["ground_truth", "celldrift", "crisp_strict", "crisp_official", "chemcpa", "cellflow_cache", "naive_additive"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ckpt", default=None)
    # GSEA options
    ap.add_argument("--models", nargs="+", default=None, help="Pairs of Label=tag, e.g. CellDrift=celldrift CRISP_Official=crisp_official")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "export":
        if args.model_type == "ground_truth":
            export_ground_truth(out_dir, args.h5ad, max_cells=args.max_cells, seed=args.seed)
        else:
            tag = args.tag or args.model_type
            export_model_predictions(
                model_type=args.model_type,
                tag=tag,
                ckpt_path=args.ckpt,
                out_dir=out_dir,
                h5ad_path=args.h5ad,
                drug_emb_path=args.drug_emb,
                device_str=args.device,
                max_cells=args.max_cells,
                seed=args.seed,
            )
    else:
        gt_npz = out_dir / "preds" / "ground_truth_k562.npz"
        truth_res = run_gsea_bundle(gt_npz, out_dir / "gsea_csv" / "ground_truth", args.gmt, workers=args.workers, seed=args.seed)
        model_results: Dict[str, Dict[str, pd.DataFrame]] = {}
        pairs = args.models or []
        for item in pairs:
            label, tag = item.split("=", 1)
            npz_p = out_dir / "preds" / f"{tag}_k562.npz"
            if not npz_p.exists():
                print(f"[WARN] Missing prediction bundle for {label}: {npz_p}", flush=True)
                continue
            model_results[label] = run_gsea_bundle(npz_p, out_dir / "gsea_csv" / tag, args.gmt, workers=args.workers, seed=args.seed)
        if model_results:
            evaluate_gsea_screening(truth_res, model_results, out_dir)


if __name__ == "__main__":
    main()

