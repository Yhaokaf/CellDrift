#!/usr/bin/env python3
"""Build Plan A Multi-Plate Tahoe-100M Strict Zero-Shot Benchmarks (Plates 3, 6, 9, 12, 14).

Two-phase zero-leakage pipeline reading exclusively from local verified parquet plates under
`/home1/lihx/CellDrift/data/tahoe100m/plates/plate{03,06,09,12,14}`:

  Phase 1 (`--phase embed --plates 3 12 --device cuda:0`):
    - Two-pass exact uniform group-level sampling per plate (Pass 1 metadata-only scan,
      Pass 2 selective `table.take` on chosen rows -> ~230K cells/plate at cap 50 trt / 400 ctrl).
    - Full 62,710-gene CSR -> `normalize_total(1e4)` + `log1p`.
    - Official `wanglab/scGPT-human` 512-dim `<cls>` embedding on ALL vocab-matched genes BEFORE HVG.
    - Caches per-plate H5AD under `data/tahoe100m/_plate_cache/`.

  Phase 2 (`--phase assemble`):
    - Builds strict Dev-Only standardized RDKit 2D parquet (`rdkit2D_embedding_tahoe5.parquet`),
      fitting mean/std strictly on `P3+P9+P12` development drugs (zero P6/P14 leakage).
    - Assembles 3 Plan A datasets (all using `plate_cell_type` for `celltype_key` & `pc_cov` so
      every training/eval group uses strictly same-plate matched DMSO controls):
        1. `tahoe100m_clean3_5khvg_scgpt.h5ad`     (P3+P12+P6, 275 drugs, 5-fold Leave-Organ-Out)
        2. `tahoe100m_rep_p6p14_5khvg_scgpt.h5ad`  (P6->P14 replicate transfer, P6-only HVGs)
        3. `tahoe100m_crossplate_5khvg_scgpt.h5ad` (P3+P9+P12 -> P6&P14 unseen drugs & dual ZS,
                                                    strictly P3+P9+P12-only HVGs)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
import scipy.sparse as sp
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

CELLDRIFT_ROOT = Path("/home1/lihx/CellDrift")
DATA_ROOT = CELLDRIFT_ROOT / "data" / "tahoe100m"
CACHE_DIR = DATA_ROOT / "_plate_cache"
PILOT_DIR = CELLDRIFT_ROOT / "outputs" / "tahoe5_pilot"
SCGPT_DIR = CELLDRIFT_ROOT / "data" / "scgpt_human"

sys.path.insert(0, str(CELLDRIFT_ROOT))
sys.path.insert(0, str(CELLDRIFT_ROOT / "scripts"))
from prepare_tahoe_plate3 import (  # noqa: E402
    build_sparse_matrix,
    extract_scgpt_embeddings,
    sanitize_label,
)

# 5-fold Leave-Organ-Out covering 44/48 = 91.7% of Tahoe cancer cell lines
FIVE_ORGAN_FOLDS: Dict[str, List[str]] = {
    "split": ["Breast", "CNS/Brain", "Uterus"],        # 7 lines
    "split2": ["Pancreas", "Liver"],                   # 9 lines (Pilot fold)
    "split3": ["Skin", "Esophagus/Stomach"],           # 6 lines
    "split4": ["Bowel"],                               # 9 lines
    "split5": ["Lung"],                                # 13 lines
}


def load_all_metadata() -> Tuple[Dict[str, Dict], Dict[str, Dict], pd.DataFrame, Dict[str, str]]:
    """Load cell line, drug, gene, and Bemis-Murcko scaffold metadata across all 5 plates."""
    meta_dir = DATA_ROOT / "metadata"
    cl_raw = pd.read_parquet(meta_dir / "cell_line_metadata.parquet")
    dr_raw = pd.read_parquet(meta_dir / "drug_metadata.parquet")
    gm_raw = pd.read_parquet(meta_dir / "gene_metadata.parquet")

    # Scaffold family mapping from outputs/tahoe5_pilot/compound_split.csv
    scaffold_map: Dict[str, str] = {}
    cs_path = PILOT_DIR / "compound_split.csv"
    if cs_path.exists():
        cs = pd.read_csv(cs_path)
        for _, r in cs.iterrows():
            d_clean = str(r["drug"]).strip()
            role = str(r["role"])
            if role == "train":
                scaffold_map[d_clean] = "dev"
            elif role == "test":
                scaf = r["scaffold"]
                seen = r["seen_scaffold"]
                if pd.isna(scaf) or not str(scaf).strip():
                    scaffold_map[d_clean] = "acyclic"
                elif str(seen).lower() == "true":
                    scaffold_map[d_clean] = "shared"
                else:
                    scaffold_map[d_clean] = "new"

    cl_rows: Dict[str, Dict] = {}
    used_ct_names: Dict[str, str] = {}
    for cvcl, sub in cl_raw.groupby("Cell_ID_Cellosaur"):
        name = sanitize_label(sub["cell_name"].iloc[0])
        if name in used_ct_names and used_ct_names[name] != str(cvcl):
            name = f"{name}-{sanitize_label(cvcl)}"
        used_ct_names[name] = str(cvcl)
        organ = str(sub["Organ"].iloc[0]).strip()
        drivers = sorted(
            set(str(x).strip() for x in sub["Driver_Gene_Symbol"].dropna().tolist() if str(x).strip())
        )
        cl_rows[str(cvcl)] = {
            "cell_line": name,
            "cell_line_id": str(cvcl),
            "organ": organ,
            "driver_genes": ",".join(drivers),
            "has_KRAS": int("KRAS" in drivers),
            "has_BRAF": int("BRAF" in drivers),
            "has_TP53": int("TP53" in drivers),
            "has_PIK3CA": int("PIK3CA" in drivers),
            "has_EGFR": int("EGFR" in drivers),
            "has_CDKN2A": int("CDKN2A" in drivers),
        }

    # Build 1-to-1 sanitized condition -> canonical SMILES map
    dr_map: Dict[str, Dict] = {}
    cond_to_smiles: Dict[str, str] = {}
    for _, r in dr_raw.iterrows():
        d_raw = str(r["drug"]).strip()
        sm = r["canonical_smiles"]
        if pd.isna(sm) or not str(sm).strip():
            continue
        mol = Chem.MolFromSmiles(str(sm).strip())
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        cond = sanitize_label(d_raw)
        # Ensure strict 1-to-1 condition -> SMILES bijection & avoid control substring collisions
        if cond.lower() in ("dmso", "control") or "dmso" in cond.lower() or "control" in cond.lower():
            cond = f"cmp-{cond}"
        if cond in cond_to_smiles and cond_to_smiles[cond] != canon:
            k = 2
            while f"{cond}-v{k}" in cond_to_smiles and cond_to_smiles[f"{cond}-v{k}"] != canon:
                k += 1
            cond = f"{cond}-v{k}"
        cond_to_smiles[cond] = canon
        dr_map[d_raw] = {
            "condition": cond,
            "SMILES": canon,
            "moa_fine": str(r["moa-fine"]) if pd.notna(r["moa-fine"]) else "unclear",
            "moa_broad": str(r["moa-broad"]) if pd.notna(r["moa-broad"]) else "unclear",
            "targets": str(r["targets"]) if pd.notna(r["targets"]) else "",
            "human_approved": str(r["human-approved"]) if pd.notna(r["human-approved"]) else "",
            "scaffold_family": scaffold_map.get(d_raw, "unknown"),
        }

    dmso_canon = Chem.MolToSmiles(Chem.MolFromSmiles("CS(=O)C"), isomericSmiles=True, canonical=True)
    dr_map["DMSO_TF"] = {
        "condition": "DMSO",
        "SMILES": dmso_canon,
        "moa_fine": "control",
        "moa_broad": "control",
        "targets": "",
        "human_approved": "control",
        "scaffold_family": "control",
    }
    return cl_rows, dr_map, gm_raw, scaffold_map


def embed_single_plate(
    plate_num: int,
    *,
    cap_trt: int = 50,
    cap_ctrl: int = 400,
    min_trt_raw: int = 100,
    min_ctrl_raw: int = 100,
    device: str = "cuda:0",
    batch_size: int = 512,
    seed: int = 1327,
    overwrite: bool = False,
) -> Path:
    """Two-pass exact uniform sampling + normalize + official scGPT-human embedding for one plate."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"plate{plate_num:02d}_sampled_scgpt.h5ad"
    if out_path.exists() and not overwrite:
        print(f"[Plate {plate_num}] Cached H5AD exists: {out_path} (skipping)", flush=True)
        return out_path

    t0 = time.time()
    cl_rows, dr_map, gm_df, _ = load_all_metadata()
    plate_dir = DATA_ROOT / "plates" / f"plate{plate_num:02d}"
    manifest_df = pd.read_csv(DATA_ROOT / "manifests" / f"plate{plate_num:02d}_samples.csv")
    sample_info: Dict[str, Tuple[str, float]] = {}
    for _, r in manifest_df.iterrows():
        sample_info[str(r["sample"])] = (str(r["drug"]).strip(), float(r["dose_uM"]))

    shards = sorted(plate_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards in {plate_dir}")
    print(
        f"\n=== [Phase 1 | Plate {plate_num}] Pass 1 metadata scan across {len(shards)} shards ===",
        flush=True,
    )

    # Pass 1: Read ONLY ['sample', 'cell_line_id'] across all shards to count & pick exact uniform rows
    # Keep track of shard offsets & group membership
    shard_row_counts: List[int] = []
    # Map (cvcl, drug_clean) -> list of (shard_idx, local_row_idx_array)
    group_locs: Dict[Tuple[str, str], List[Tuple[int, np.ndarray]]] = defaultdict(list)
    group_totals: Dict[Tuple[str, str], int] = defaultdict(int)

    for si, spath in enumerate(shards):
        tbl = pq.read_table(spath, columns=["sample", "cell_line_id"])
        n_rows = tbl.num_rows
        shard_row_counts.append(n_rows)
        s_arr = tbl["sample"].to_numpy(zero_copy_only=False)
        c_arr = tbl["cell_line_id"].to_numpy(zero_copy_only=False)

        # Group by sample first (at most a few samples per shard -> ultra fast)
        s_pd = pd.Series(s_arr)
        for samp, pos_idx in s_pd.groupby(s_pd, sort=False).groups.items():
            samp_str = str(samp)
            if samp_str not in sample_info:
                continue
            drug_clean, dose_uM = sample_info[samp_str]
            is_ctrl = drug_clean == "DMSO_TF"
            if (not is_ctrl) and (abs(dose_uM - 5.0) > 1e-6):
                continue
            if drug_clean not in dr_map:
                continue
            pos_np = np.asarray(pos_idx, dtype=np.int32)
            sub_c = pd.Series(c_arr[pos_np])
            for cvcl, rel_idx in sub_c.groupby(sub_c, sort=False).groups.items():
                cvcl_str = str(cvcl)
                if cvcl_str not in cl_rows:
                    continue
                loc_rows = pos_np[np.asarray(rel_idx, dtype=np.int32)]
                key = (cvcl_str, drug_clean)
                group_locs[key].append((si, loc_rows))
                group_totals[key] += len(loc_rows)

    # Filter eligible cell lines (>= min_ctrl_raw DMSO) and treated groups (>= min_trt_raw)
    valid_lines = {
        cvcl
        for (cvcl, drug_clean), cnt in group_totals.items()
        if drug_clean == "DMSO_TF" and cnt >= min_ctrl_raw
    }
    rng = np.random.default_rng(seed + plate_num * 1009)
    # Build per-shard selection lists: shard_picks[si] = list of (local_row_idx, cvcl, drug_clean)
    shard_picks: Dict[int, List[Tuple[np.ndarray, str, str]]] = defaultdict(list)
    n_selected_total = 0
    n_trt_groups = 0

    for (cvcl, drug_clean), chunks in sorted(group_locs.items()):
        if cvcl not in valid_lines:
            continue
        tot = group_totals[(cvcl, drug_clean)]
        is_ctrl = drug_clean == "DMSO_TF"
        if (not is_ctrl) and tot < min_trt_raw:
            continue
        cap = cap_ctrl if is_ctrl else cap_trt
        if tot <= cap:
            chosen_global = np.arange(tot, dtype=np.int64)
        else:
            chosen_global = np.sort(rng.choice(tot, size=cap, replace=False))
        # Map chosen_global back onto (si, loc_rows)
        offset = 0
        ptr = 0
        n_ch = len(chosen_global)
        for si, loc_rows in chunks:
            m = len(loc_rows)
            # Find chosen_global entries in [offset, offset + m)
            hi = ptr
            end_off = offset + m
            while hi < n_ch and chosen_global[hi] < end_off:
                hi += 1
            if hi > ptr:
                rel = chosen_global[ptr:hi] - offset
                shard_picks[si].append((loc_rows[rel], cvcl, drug_clean))
                ptr = hi
            offset = end_off
            if ptr >= n_ch:
                break
        n_selected_total += n_ch
        if not is_ctrl:
            n_trt_groups += 1

    print(
        f"  [Plate {plate_num}] Pass 1 done in {time.time() - t0:.1f}s | "
        f"valid_lines={len(valid_lines)} | trt_groups={n_trt_groups:,} | "
        f"selected_cells={n_selected_total:,} across {len(shard_picks)}/{len(shards)} shards",
        flush=True,
    )

    # Pass 2: Selective read of genes & expressions ONLY for picked rows
    t2 = time.time()
    genes_list: List[np.ndarray] = []
    expr_list: List[np.ndarray] = []
    obs_list: List[Dict] = []
    plate_tag = f"P{plate_num}"

    for si in sorted(shard_picks.keys()):
        picks = shard_picks[si]
        all_rows = np.concatenate([p[0] for p in picks])
        # Track metadata aligned with all_rows
        meta_cvcl: List[str] = []
        meta_drug: List[str] = []
        for arr, cvcl, drug_clean in picks:
            k = len(arr)
            meta_cvcl.extend([cvcl] * k)
            meta_drug.extend([drug_clean] * k)

        tbl = pq.read_table(shards[si], columns=["sample", "genes", "expressions"])
        sub = tbl.take(all_rows)
        s_col = sub["sample"].to_pylist()
        g_col = sub["genes"].to_pylist()
        e_col = sub["expressions"].to_pylist()

        for samp, g_raw, e_raw, cvcl, drug_clean in zip(s_col, g_col, e_col, meta_cvcl, meta_drug):
            g_arr = np.asarray(g_raw, dtype=np.int32)
            e_arr = np.asarray(e_raw, dtype=np.float32)
            # Skip leading marker element if negative expression (-2) per Tahoe upstream spec
            if len(e_arr) > 0 and e_arr[0] < 0:
                g_arr = g_arr[1:]
                e_arr = e_arr[1:]
            genes_list.append(g_arr)
            expr_list.append(e_arr)
            ct_m = cl_rows[cvcl]
            dr_m = dr_map[drug_clean]
            is_ctrl = 1 if drug_clean == "DMSO_TF" else 0
            pct = f"{plate_tag}-{ct_m['cell_line']}"
            obs_list.append(
                {
                    "plate": f"plate{plate_num}",
                    "plate_num": int(plate_num),
                    "plate_cell_type": pct,
                    "cell_line": ct_m["cell_line"],
                    "cell_line_id": ct_m["cell_line_id"],
                    "organ": ct_m["organ"],
                    "driver_genes": ct_m["driver_genes"],
                    "has_KRAS": ct_m["has_KRAS"],
                    "has_BRAF": ct_m["has_BRAF"],
                    "has_TP53": ct_m["has_TP53"],
                    "has_PIK3CA": ct_m["has_PIK3CA"],
                    "has_EGFR": ct_m["has_EGFR"],
                    "has_CDKN2A": ct_m["has_CDKN2A"],
                    "condition": dr_m["condition"],
                    "drug_raw": drug_clean,
                    "SMILES": dr_m["SMILES"],
                    "moa_fine": dr_m["moa_fine"],
                    "moa_broad": dr_m["moa_broad"],
                    "targets": dr_m["targets"],
                    "human_approved": dr_m["human_approved"],
                    "scaffold_family": dr_m["scaffold_family"],
                    "dose_uM": 0.0 if is_ctrl else 5.0,
                    "dose_val": 0.0 if is_ctrl else 1.0,
                    "control": is_ctrl,
                    "sample": str(samp),
                    "cov_drug_name": f"{pct}_{dr_m['condition']}",
                }
            )
        del tbl, sub

    print(
        f"  [Plate {plate_num}] Pass 2 selective read done in {time.time() - t2:.1f}s ({len(obs_list):,} cells)",
        flush=True,
    )

    obs_df = pd.DataFrame(obs_list)
    obs_df.index = [f"tahoe_p{plate_num}_{i}" for i in range(len(obs_df))]
    X_raw, gene_symbols = build_sparse_matrix(genes_list, expr_list, gm_df)
    del genes_list, expr_list, obs_list
    gc.collect()

    adata = ad.AnnData(X=X_raw, obs=obs_df)
    adata.var_names = pd.Index(gene_symbols)
    adata.var_names_make_unique()
    adata.var["gene_name"] = adata.var_names.astype(str)

    print(f"  [Plate {plate_num}] normalize_total(1e4) + log1p...", flush=True)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = adata.X.tocsr().astype(np.float32)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    X_scgpt = extract_scgpt_embeddings(
        adata.X,
        adata.var_names.to_numpy(),
        SCGPT_DIR,
        device=dev,
        max_length=1200,
        batch_size=batch_size,
        seed=42,
    )
    adata.obsm["X_scGPT"] = X_scgpt.astype(np.float32)

    adata.write_h5ad(out_path)
    sz_mb = out_path.stat().st_size / (1024**2)
    print(
        f"=== [Plate {plate_num}] Saved {out_path} ({sz_mb:.0f} MB, shape={adata.shape}) in {(time.time()-t0)/60:.1f} min ===",
        flush=True,
    )
    return out_path


def build_dev_only_rdkit_parquet(
    dev_smiles: Sequence[str],
    all_smiles: Sequence[str],
    out_path: Path,
) -> pd.DataFrame:
    """Compute RDKit 2D descriptors standardized STRICTLY on development-plate drugs only."""
    desc_fns = [fn for _, fn in Descriptors.descList]
    all_unique = sorted(set(str(s) for s in all_smiles))
    dev_set = set(str(s) for s in dev_smiles)

    def _featurize(smiles_seq: Sequence[str]) -> np.ndarray:
        rows = []
        for sm in smiles_seq:
            mol = Chem.MolFromSmiles(sm)
            if mol is None:
                raise ValueError(f"RDKit failed to parse SMILES: {sm}")
            vals = []
            for fn in desc_fns:
                try:
                    v = float(fn(mol))
                    if not np.isfinite(v):
                        v = 0.0
                except Exception:
                    v = 0.0
                vals.append(v)
            rows.append(vals)
        return np.clip(np.asarray(rows, dtype=np.float64), -1e6, 1e6)

    mat_all = _featurize(all_unique)
    dev_mask = np.array([s in dev_set for s in all_unique], dtype=bool)
    if dev_mask.sum() < 10:
        raise ValueError("Too few development drugs for RDKit standardization")

    mat_dev = mat_all[dev_mask]
    std_dev = mat_dev.std(axis=0)
    keep = std_dev > 1e-8
    mat_all = mat_all[:, keep]
    mat_dev = mat_dev[:, keep]

    mean_dev = mat_dev.mean(axis=0, keepdims=True)
    std_dev = mat_dev.std(axis=0, keepdims=True)
    norm = (mat_all - mean_dev) / std_dev
    norm = np.clip(np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0).astype(np.float32)

    assert np.isfinite(norm).all(), "Non-finite values in RDKit table"
    cols = [f"latent_{i + 1}" for i in range(norm.shape[1])]
    df = pd.DataFrame(norm, index=all_unique, columns=cols)
    df.to_parquet(out_path)
    print(
        f"[RDKit Dev-Only] Saved {df.shape} (fitted strictly on {dev_mask.sum()} dev SMILES, "
        f"applied to {len(all_unique)} total SMILES) -> {out_path}",
        flush=True,
    )
    return df


def compute_plate_matched_degs(adata: ad.AnnData, n_genes: int = 50) -> Dict[str, List[str]]:
    """Welch t-test top-n DEGs per cov_drug_name strictly against same-plate matched DMSO controls."""
    t0 = time.time()
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    obs = adata.obs
    var_names = adata.var_names.to_numpy()
    pct_vals = obs["plate_cell_type"].astype(str).to_numpy()
    ctrl_vals = obs["control"].to_numpy() == 1
    comb_vals = obs["cov_drug_name"].astype(str).to_numpy()

    ctrl_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for pct in np.unique(pct_vals):
        pos_c = np.flatnonzero(ctrl_vals & (pct_vals == pct))
        if len(pos_c) < 2:
            continue
        Xc = X_csr[pos_c].toarray().astype(np.float64)
        ctrl_stats[str(pct)] = (Xc.mean(axis=0), Xc.var(axis=0, ddof=1) / len(Xc))

    de_dict: Dict[str, List[str]] = {}
    trt_pos = np.flatnonzero(~ctrl_vals)
    df_t = pd.DataFrame({"comb": comb_vals[trt_pos], "pos": trt_pos})
    for comb, sub in df_t.groupby("comb", observed=True):
        pos_t = sub["pos"].to_numpy()
        if len(pos_t) < 2:
            continue
        pct = str(pct_vals[pos_t[0]])
        if pct not in ctrl_stats:
            continue
        Xt = X_csr[pos_t].toarray().astype(np.float64)
        mt = Xt.mean(axis=0)
        vt = Xt.var(axis=0, ddof=1)
        mc, vc_over_nc = ctrl_stats[pct]
        denom = np.sqrt(vt / len(Xt) + vc_over_nc)
        tstat = np.divide(mt - mc, denom, out=np.zeros_like(mt), where=denom > 0)
        top_idx = np.argsort(-np.abs(tstat))[:n_genes]
        de_dict[str(comb)] = var_names[top_idx].tolist()

    print(
        f"  [DEGs] Computed same-plate Welch top-{n_genes} DEGs for {len(de_dict):,} groups in {time.time()-t0:.1f}s",
        flush=True,
    )
    return de_dict


def _stratified_train_test(
    obs: pd.DataFrame,
    ood_mask: np.ndarray,
    rng: np.random.Generator,
    test_frac: float = 0.15,
) -> np.ndarray:
    """Assign 'ood' on ood_mask and stratified train/test on remaining rows (guaranteeing controls in test)."""
    sp_arr = np.full(len(obs), "train", dtype=object)
    sp_arr[ood_mask] = "ood"
    seen_idx = np.flatnonzero(~ood_mask)
    combs = obs["cov_drug_name"].astype(str).to_numpy()[seen_idx]
    df_s = pd.DataFrame({"comb": combs, "pos": seen_idx})
    for _, sub in df_s.groupby("comb", observed=True):
        pos = sub["pos"].to_numpy()
        if len(pos) < 12:
            continue
        n_test = max(6, int(round(test_frac * len(pos))))
        if len(pos) - n_test < 6:
            continue
        pick = rng.choice(pos, size=n_test, replace=False)
        sp_arr[pick] = "test"
    return sp_arr


def _select_hvgs_on_mask(adata_full: ad.AnnData, fit_mask: np.ndarray, n_hvgs: int = 5000) -> np.ndarray:
    """Select top-n Seurat HVGs strictly on rows matching fit_mask."""
    sub = ad.AnnData(X=adata_full.X[fit_mask].copy())
    sub.var_names = adata_full.var_names.copy()
    sc.pp.highly_variable_genes(sub, n_top_genes=n_hvgs, flavor="seurat")
    hv = sub.var["highly_variable"].to_numpy()
    del sub
    gc.collect()
    return hv


def _verify_all_splits(adata: ad.AnnData, ds_name: str, split_cols: Sequence[str], seed: int) -> None:
    """Assert protocol contract, 1-to-1 condition->SMILES, 1-underscore cov_drug_name, and PRnet batch guard."""
    sys.path.insert(0, str(CELLDRIFT_ROOT / "scripts" / "fairness_audit"))
    from celldrift.data import DATASET_PRESETS
    from protocol import contract

    cfg = DATASET_PRESETS[ds_name]
    pairs = adata.obs[[cfg.perturbation_key, cfg.smiles_key]].astype(str).drop_duplicates()
    assert not pairs[cfg.perturbation_key].duplicated().any(), f"{ds_name}: duplicate SMILES for condition!"
    combs = adata.obs[cfg.pert_category].astype(str)
    bad_u = combs[combs.str.count("_") != 1]
    assert len(bad_u) == 0, f"{ds_name}: cov_drug_name must have exactly 1 underscore! sample={bad_u.head(3).tolist()}"

    ctrl = adata.obs[cfg.control_key].to_numpy() == 1
    for sp_col in split_cols:
        tr_idx, meta = contract(adata, cfg, ds_name, sp_col, seed)
        n_trt_tr = int((~ctrl[tr_idx]).sum())
        if n_trt_tr % 512 == 1:
            print(f"  [WARN] {ds_name}:{sp_col} n_trt_tr={n_trt_tr} == 1 mod 512 (PRnet BatchNorm guard!)", flush=True)
        print(
            f"  [VERIFY OK] {ds_name}:{sp_col:14s} | train={meta['n_train']:,} (removed={meta['n_removed']}, "
            f"trt={n_trt_tr:,}) | test={meta['n_test']:,} | ood={meta['n_ood']:,} | held_pcts={len(meta['held_out'])}",
            flush=True,
        )


def assemble_plan_a(n_hvgs: int = 5000, seed: int = 1327, skip_existing: bool = False) -> None:
    """Assemble RDKit Dev-Only Parquet + tahoe_clean3 + tahoe_rep + tahoe_crossplate H5ADs."""
    t_all = time.time()
    plates = [3, 6, 9, 12, 14]
    adatas: Dict[int, ad.AnnData] = {}
    for p in plates:
        path = CACHE_DIR / f"plate{p:02d}_sampled_scgpt.h5ad"
        if not path.exists():
            raise FileNotFoundError(f"Missing embedded plate cache: {path}. Run --phase embed first.")
        print(f"[Assemble] Loading {path}...", flush=True)
        adatas[p] = sc.read_h5ad(path)

    # 1. Strict Dev-Only RDKit 2D Parquet (fitted ONLY on P3+P9+P12 non-control drugs!)
    dev_smiles = set()
    all_smiles = set()
    for p in plates:
        obs = adatas[p].obs
        all_smiles.update(obs["SMILES"].astype(str).unique().tolist())
        if p in (3, 9, 12):
            dev_smiles.update(obs.loc[obs["control"] == 0, "SMILES"].astype(str).unique().tolist())
    rdkit_path = DATA_ROOT / "rdkit2D_embedding_tahoe5.parquet"
    build_dev_only_rdkit_parquet(sorted(dev_smiles), sorted(all_smiles), rdkit_path)

    # 2. Dataset 1: tahoe_clean3 (P3 + P12 + P6, 5-Fold Leave-Organ-Out)
    p_clean3 = DATA_ROOT / "tahoe100m_clean3_5khvg_scgpt.h5ad"
    if not (skip_existing and p_clean3.exists()):
        print("\n=== Building Dataset 1: tahoe_clean3 (P3 + P12 + P6) ===", flush=True)
        a_full = ad.concat([adatas[3], adatas[12], adatas[6]], join="inner", merge="same")
        a_full.X = a_full.X.tocsr().astype(np.float32)
        hv = _select_hvgs_on_mask(a_full, np.ones(a_full.n_obs, dtype=bool), n_hvgs=n_hvgs)
        a_c3 = a_full[:, hv].copy()
        del a_full
        gc.collect()
        a_c3.var["gene_name"] = a_c3.var_names.astype(str)
        a_c3.uns["rank_genes_groups_cov"] = compute_plate_matched_degs(a_c3, n_genes=50)

        rng = np.random.default_rng(seed)
        organs = a_c3.obs["organ"].astype(str).to_numpy()
        for sp_col, ood_orgs in FIVE_ORGAN_FOLDS.items():
            a_c3.obs[sp_col] = _stratified_train_test(a_c3.obs, np.isin(organs, ood_orgs), rng)
        _verify_all_splits(a_c3, "tahoe_clean3", list(FIVE_ORGAN_FOLDS.keys()), seed)
        a_c3.write_h5ad(p_clean3)
        print(
            f"[SAVED] {p_clean3} ({p_clean3.stat().st_size/(1024**3):.2f} GB) | shape={a_c3.shape} | "
            f"drugs={a_c3.obs['condition'].nunique()} | lines={a_c3.obs['cell_line'].nunique()}",
            flush=True,
        )
        del a_c3
        gc.collect()

    # 3. Dataset 2: tahoe_rep (P6 -> P14 cross-plate replicate & unseen-organ transfer, P6-only HVGs)
    p_rep = DATA_ROOT / "tahoe100m_rep_p6p14_5khvg_scgpt.h5ad"
    if not (skip_existing and p_rep.exists()):
        print("\n=== Building Dataset 2: tahoe_rep (P6 -> P14 replicate pair, P6-only HVGs) ===", flush=True)
        # Restrict to shared drugs present on BOTH P6 and P14 (92 drugs + DMSO)
        d_p6 = set(adatas[6].obs["condition"].astype(str).unique())
        d_p14 = set(adatas[14].obs["condition"].astype(str).unique())
        shared_d = d_p6 & d_p14
        a6 = adatas[6][adatas[6].obs["condition"].astype(str).isin(shared_d)].copy()
        a14 = adatas[14][adatas[14].obs["condition"].astype(str).isin(shared_d)].copy()
        a_full = ad.concat([a6, a14], join="inner", merge="same")
        del a6, a14
        a_full.X = a_full.X.tocsr().astype(np.float32)

        # Strict P6-only HVG selection (zero P14 leakage)
        p6_mask = a_full.obs["plate_num"].to_numpy() == 6
        hv = _select_hvgs_on_mask(a_full, p6_mask, n_hvgs=n_hvgs)
        a_rep = a_full[:, hv].copy()
        del a_full
        gc.collect()
        a_rep.var["gene_name"] = a_rep.var_names.astype(str)
        a_rep.uns["rank_genes_groups_cov"] = compute_plate_matched_degs(a_rep, n_genes=50)

        rng = np.random.default_rng(seed + 100)
        organs = a_rep.obs["organ"].astype(str).to_numpy()
        is_p14 = a_rep.obs["plate_num"].to_numpy() == 14
        rep_splits = {
            "split": FIVE_ORGAN_FOLDS["split"],
            "split2": FIVE_ORGAN_FOLDS["split2"],
            "split3": FIVE_ORGAN_FOLDS["split3"],
        }
        for sp_col, ood_orgs in rep_splits.items():
            # Train ONLY on Plate 6 seen organs; OOD = Plate 6 unseen organs + ALL Plate 14
            ood_mask = is_p14 | np.isin(organs, ood_orgs)
            a_rep.obs[sp_col] = _stratified_train_test(a_rep.obs, ood_mask, rng)
        _verify_all_splits(a_rep, "tahoe_rep", list(rep_splits.keys()), seed)
        a_rep.write_h5ad(p_rep)
        print(
            f"[SAVED] {p_rep} ({p_rep.stat().st_size/(1024**3):.2f} GB) | shape={a_rep.shape} | "
            f"drugs={a_rep.obs['condition'].nunique()} | lines={a_rep.obs['cell_line'].nunique()}",
            flush=True,
        )
        del a_rep
        gc.collect()

    # 4. Dataset 3: tahoe_crossplate (P3+P9+P12 -> P6&P14 unseen drugs & dual zero-shot, STRICT Dev-only HVGs!)
    p_cp = DATA_ROOT / "tahoe100m_crossplate_5khvg_scgpt.h5ad"
    if not (skip_existing and p_cp.exists()):
        print("\n=== Building Dataset 3: tahoe_crossplate (P3+P9+P12 -> P6&P14, STRICT Dev-only HVGs) ===", flush=True)
        # Restrict P6 & P14 to the 92 shared valid unseen drugs + DMSO so P6 & P14 are 100% matched!
        d_p6 = set(adatas[6].obs["condition"].astype(str).unique())
        d_p14 = set(adatas[14].obs["condition"].astype(str).unique())
        shared_test_d = d_p6 & d_p14
        # Double-check ZERO canonical SMILES overlap between dev (P3+P9+P12) and test (P6+P14)
        dev_nonctrl_sm = set()
        for p in (3, 9, 12):
            dev_nonctrl_sm.update(adatas[p].obs.loc[adatas[p].obs["control"] == 0, "SMILES"].astype(str))
        test_nonctrl_sm = set(
            adatas[6].obs.loc[
                (adatas[6].obs["control"] == 0) & (adatas[6].obs["condition"].astype(str).isin(shared_test_d)),
                "SMILES",
            ].astype(str)
        )
        overlap = dev_nonctrl_sm & test_nonctrl_sm
        assert len(overlap) == 0, f"SMILES overlap between dev and P6/P14: {overlap}"

        a6 = adatas[6][adatas[6].obs["condition"].astype(str).isin(shared_test_d)].copy()
        a14 = adatas[14][adatas[14].obs["condition"].astype(str).isin(shared_test_d)].copy()
        a_full = ad.concat([adatas[3], adatas[9], adatas[12], a6, a14], join="inner", merge="same")
        del a6, a14, adatas
        gc.collect()
        a_full.X = a_full.X.tocsr().astype(np.float32)

        # STRICT Dev-only HVG selection (ZERO P6/P14 cells ever touched!)
        dev_mask = np.isin(a_full.obs["plate_num"].to_numpy(), [3, 9, 12])
        hv = _select_hvgs_on_mask(a_full, dev_mask, n_hvgs=n_hvgs)
        a_cp = a_full[:, hv].copy()
        del a_full
        gc.collect()
        a_cp.var["gene_name"] = a_cp.var_names.astype(str)
        a_cp.uns["rank_genes_groups_cov"] = compute_plate_matched_degs(a_cp, n_genes=50)

        rng = np.random.default_rng(seed + 200)
        organs = a_cp.obs["organ"].astype(str).to_numpy()
        is_test_plate = np.isin(a_cp.obs["plate_num"].to_numpy(), [6, 14])

        # split_newdrug: all 48 lines on P3+P9+P12 train -> all 48 lines on P6+P14 unseen drugs OOD
        a_cp.obs["split_newdrug"] = _stratified_train_test(a_cp.obs, is_test_plate, rng)
        # 3 Dual Zero-Shot folds: hold out OOD organs from P3+P9+P12 AND hold out ALL P6+P14
        dual_folds = {
            "split_dual_f1": FIVE_ORGAN_FOLDS["split"],
            "split_dual_f2": FIVE_ORGAN_FOLDS["split2"],
            "split_dual_f3": FIVE_ORGAN_FOLDS["split3"],
        }
        for sp_col, ood_orgs in dual_folds.items():
            ood_mask = is_test_plate | np.isin(organs, ood_orgs)
            a_cp.obs[sp_col] = _stratified_train_test(a_cp.obs, ood_mask, rng)

        all_cp_splits = ["split_newdrug", "split_dual_f1", "split_dual_f2", "split_dual_f3"]
        _verify_all_splits(a_cp, "tahoe_crossplate", all_cp_splits, seed)
        a_cp.write_h5ad(p_cp)
        print(
            f"[SAVED] {p_cp} ({p_cp.stat().st_size/(1024**3):.2f} GB) | shape={a_cp.shape} | "
            f"drugs={a_cp.obs['condition'].nunique()} | lines={a_cp.obs['cell_line'].nunique()}",
            flush=True,
        )

    print(f"\n=== ALL PLAN A DATASETS ASSEMBLED in {(time.time()-t_all)/60:.1f} min ===", flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["embed", "assemble"], required=True)
    ap.add_argument("--plates", type=int, nargs="+", default=[3, 6, 9, 12, 14])
    ap.add_argument("--cap-trt", type=int, default=50)
    ap.add_argument("--cap-ctrl", type=int, default=400)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-hvgs", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1327)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.phase == "embed":
        for p in args.plates:
            embed_single_plate(
                p,
                cap_trt=args.cap_trt,
                cap_ctrl=args.cap_ctrl,
                device=args.device,
                batch_size=args.batch_size,
                seed=args.seed,
                overwrite=args.overwrite,
            )
    else:
        assemble_plan_a(n_hvgs=args.n_hvgs, seed=args.seed, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
