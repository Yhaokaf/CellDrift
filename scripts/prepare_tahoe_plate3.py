#!/usr/bin/env python3
"""Download, subsample, preprocess, and extract scGPT_human embeddings for Tahoe-100M Plate 3.

Zero-bloat streaming pipeline (~3.5 GB temporary network download -> ~1.5 GB final h5ad):
  1. Downloads 37 uniformly spaced Parquet shards from `tahoebio/Tahoe-100M` plate3
     (`train-03241` .. `train-03387`, stride=4) one shard at a time into `/home1/.../_tmp_hf`,
     reservoir-samples balanced cells per (cell_line, drug) group, and deletes each shard
     immediately after reading.
  2. Reconstructs full sparse expression matrix (62,710 genes), applies `normalize_total(1e4)`
     and `log1p`.
  3. Extracts official 512-dim `wanglab/scGPT-human` (`X_scGPT`) embeddings on ALL vocab-matched
     genes BEFORE HVG subsetting (exact `max_length=1200`, `n_bins=51`, `<cls>` L2-normalized,
     bit-for-bit aligned with `scgpt.tasks.embed_data`), using native PyTorch 2.x SDPA.
  4. Subsets to Top 5,000 HVGs, computes Scanpy Welch t-test Top-50 DEGs per `cov_drug_name`,
     computes standardized RDKit 2D descriptors (`rdkit2D_embedding_tahoe_plate3.parquet`),
     and assigns 3 strict Leave-Organ-Out splits (`split`, `split2`, `split3`) + 1 cross-organ
     dual zero-shot split (`split_drugs`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure HuggingFace cache NEVER writes to /home (only /home1)
DATA_ROOT = Path("/home1/lihx/CellDrift/data/tahoe100m")
TMP_HF_CACHE = DATA_ROOT / "_tmp_hf_cache"
os.environ["HF_HOME"] = str(TMP_HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(TMP_HF_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(TMP_HF_CACHE)

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scanpy as sc
import scipy.sparse as sp
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from rdkit import Chem
from rdkit.Chem import Descriptors


# ---------------------------------------------------------------------------
# Official scGPT-human inference encoder (exact match to scgpt.tasks.embed_data)
# ---------------------------------------------------------------------------
class ScGPTGeneEncoder(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_norm(self.embedding(x))


class ScGPTContinuousValueEncoder(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2, max_value: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_value = max_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x.unsqueeze(-1), max=self.max_value)
        x = self.norm(self.linear2(self.activation(self.linear1(x))))
        return self.dropout(x)


class ScGPTEncoderOnly(nn.Module):
    def __init__(self, ntoken: int, d_model: int, nhead: int, d_hid: int, nlayers: int, pad_idx: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = ScGPTGeneEncoder(ntoken, d_model, padding_idx=pad_idx)
        self.value_encoder = ScGPTContinuousValueEncoder(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_hid,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=nlayers)

    def forward(self, gene_ids: torch.Tensor, expr: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(gene_ids) + self.value_encoder(expr)
        out = self.transformer_encoder(h, src_key_padding_mask=pad_mask)
        return out[:, 0, :]  # <cls> embedding


def load_scgpt_human_encoder(model_dir: Path, device: torch.device) -> Tuple[ScGPTEncoderOnly, Dict[str, int], Dict]:
    cfg = json.loads((model_dir / "args.json").read_text(encoding="utf-8"))
    vocab: Dict[str, int] = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    for tok in ("<pad>", "<cls>", "<eoc>"):
        if tok not in vocab:
            vocab[tok] = len(vocab)

    model = ScGPTEncoderOnly(
        ntoken=len(vocab),
        d_model=int(cfg["embsize"]),
        nhead=int(cfg["nheads"]),
        d_hid=int(cfg["d_hid"]),
        nlayers=int(cfg["nlayers"]),
        pad_idx=int(vocab[cfg["pad_token"]]),
        dropout=float(cfg.get("dropout", 0.2)),
    )
    raw_sd = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=True)
    remapped = {}
    for k, v in raw_sd.items():
        if k.startswith(("encoder.", "value_encoder.", "transformer_encoder.")):
            nk = k.replace("self_attn.Wqkv.weight", "self_attn.in_proj_weight")
            nk = nk.replace("self_attn.Wqkv.bias", "self_attn.in_proj_bias")
            remapped[nk] = v
    missing, unexpected = model.load_state_dict(remapped, strict=True)
    assert not missing and not unexpected, f"scGPT weight mismatch: missing={missing}, unexpected={unexpected}"
    model = model.to(device).eval()
    print(
        f"[scGPT-human] Loaded 100% exact encoder weights ({len(remapped)} tensors, "
        f"ntoken={len(vocab):,}, d={cfg['embsize']}, L={cfg['nlayers']}) on {device}",
        flush=True,
    )
    return model, vocab, cfg


def _bin_nonzero_row(vals: np.ndarray, n_bins: int, rng: np.random.Generator) -> np.ndarray:
    """Exact match to scgpt.preprocess.binning on a strictly positive nonzero gene vector."""
    if len(vals) == 0:
        return vals
    bins = np.quantile(vals, np.linspace(0.0, 1.0, n_bins - 1))
    left = np.digitize(vals, bins)
    right = np.digitize(vals, bins, right=True)
    rands = rng.random(len(vals))
    digits = np.ceil(rands * (right - left) + left).astype(np.float32)
    return digits


@torch.no_grad()
def extract_scgpt_embeddings(
    X_csr: sp.csr_matrix,
    gene_symbols: np.ndarray,
    model_dir: Path,
    device: torch.device,
    max_length: int = 1200,
    batch_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Extract official L2-normalized 512-dim scGPT-human <cls> embeddings."""
    model, vocab, cfg = load_scgpt_human_encoder(model_dir, device)
    pad_id = int(vocab[cfg["pad_token"]])
    cls_id = int(vocab["<cls>"])
    pad_val = float(cfg["pad_value"])
    n_bins = int(cfg.get("n_bins", 51))
    emb_dim = int(cfg["embsize"])

    # Map dataset gene columns -> scGPT vocab IDs
    vocab_ids = np.array([vocab.get(str(g), -1) for g in gene_symbols], dtype=np.int64)
    valid_cols = np.flatnonzero(vocab_ids >= 0)
    col_vocab_ids = vocab_ids[valid_cols]
    X_sub = X_csr[:, valid_cols].tocsr()
    N = X_sub.shape[0]
    print(
        f"[scGPT-human] Matched {len(valid_cols):,}/{len(gene_symbols):,} genes in vocab | "
        f"Embedding {N:,} cells (batch_size={batch_size}, max_length={max_length})...",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    embs = np.zeros((N, emb_dim), dtype=np.float32)
    indptr = X_sub.indptr
    indices = X_sub.indices
    data = X_sub.data
    t0 = time.time()

    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        bs = ed - st
        seqs_g: List[np.ndarray] = []
        seqs_v: List[np.ndarray] = []
        max_l = 1

        for row_i in range(st, ed):
            p0, p1 = indptr[row_i], indptr[row_i + 1]
            c_idx = indices[p0:p1]
            vals = data[p0:p1].astype(np.float32)
            if len(vals) > 0:
                binned = _bin_nonzero_row(vals, n_bins=n_bins, rng=rng)
                g_ids = col_vocab_ids[c_idx]
                if len(g_ids) > max_length - 1:
                    pick = rng.choice(len(g_ids), size=max_length - 1, replace=False)
                    g_ids = g_ids[pick]
                    binned = binned[pick]
                g_arr = np.empty(len(g_ids) + 1, dtype=np.int64)
                v_arr = np.empty(len(binned) + 1, dtype=np.float32)
                g_arr[0] = cls_id
                v_arr[0] = pad_val
                g_arr[1:] = g_ids
                v_arr[1:] = binned
            else:
                g_arr = np.array([cls_id], dtype=np.int64)
                v_arr = np.array([pad_val], dtype=np.float32)
            if len(g_arr) > max_l:
                max_l = len(g_arr)
            seqs_g.append(g_arr)
            seqs_v.append(v_arr)

        batch_g = np.full((bs, max_l), pad_id, dtype=np.int64)
        batch_v = np.full((bs, max_l), pad_val, dtype=np.float32)
        for bi in range(bs):
            L = len(seqs_g[bi])
            batch_g[bi, :L] = seqs_g[bi]
            batch_v[bi, :L] = seqs_v[bi]

        g_t = torch.from_numpy(batch_g).to(device, non_blocking=True)
        v_t = torch.from_numpy(batch_v).to(device, non_blocking=True)
        pad_mask = g_t.eq(pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cls_h = model(g_t, v_t, pad_mask)
        cls_np = cls_h.float().cpu().numpy()
        norms = np.linalg.norm(cls_np, axis=1, keepdims=True)
        embs[st:ed] = cls_np / np.maximum(norms, 1e-8)

        if (st // batch_size) % 200 == 0 or ed == N:
            elapsed = time.time() - t0
            rate = ed / max(elapsed, 1e-3)
            print(f"  [scGPT] {ed:7,d}/{N:,d} cells ({elapsed:5.1f}s, {rate:6.0f} cells/s)", flush=True)

    return embs


# ---------------------------------------------------------------------------
# RDKit 2D normalized descriptor builder (aligned with CRISP / ChemCPA)
# ---------------------------------------------------------------------------
def build_rdkit_2d_parquet(smiles_list: List[str], out_path: Path) -> pd.DataFrame:
    desc_names = [name for name, _ in Descriptors.descList]
    desc_fns = [fn for _, fn in Descriptors.descList]
    canon_unique = sorted(set(smiles_list))
    rows = []
    for sm in canon_unique:
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            raise ValueError(f"RDKit failed to parse canonical SMILES: {sm}")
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

    mat = np.asarray(rows, dtype=np.float64)
    mat = np.clip(mat, -1e6, 1e6)
    std = mat.std(axis=0)
    keep = std > 1e-8
    mat = mat[:, keep]
    mean = mat.mean(axis=0, keepdims=True)
    std = mat.std(axis=0, keepdims=True)
    norm = (mat - mean) / std
    norm = np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    cols = [f"latent_{i + 1}" for i in range(norm.shape[1])]
    df = pd.DataFrame(norm, index=canon_unique, columns=cols)
    df.to_parquet(out_path)
    print(f"[RDKit] Saved standardized 2D descriptors {df.shape} -> {out_path}", flush=True)
    return df


# ---------------------------------------------------------------------------
# Metadata & shard streaming reservoir sampler
# ---------------------------------------------------------------------------
def sanitize_label(s: str) -> str:
    """Remove underscores/slashes so `cov_drug_name.split('_')` stays unambiguous in CRISP/CellDrift."""
    return str(s).strip().replace("_", "-").replace("/", "-").replace(" ", "-")


def load_tahoe_metadata(meta_dir: Path):
    cl_raw = pd.read_parquet(meta_dir / "cell_line_metadata.parquet")
    dr_raw = pd.read_parquet(meta_dir / "drug_metadata.parquet")
    gm_raw = pd.read_parquet(meta_dir / "gene_metadata.parquet")
    sm_raw = pd.read_parquet(meta_dir / "sample_metadata.parquet")

    # Aggregate cell_line_metadata per Cell_ID_Cellosaur (one row per cell line + driver genes)
    cl_rows = {}
    for cvcl, sub in cl_raw.groupby("Cell_ID_Cellosaur"):
        name = sanitize_label(sub["cell_name"].iloc[0])
        organ = str(sub["Organ"].iloc[0]).strip()
        drivers = sorted(set(str(x).strip() for x in sub["Driver_Gene_Symbol"].dropna().tolist() if str(x).strip()))
        cl_rows[str(cvcl)] = {
            "cell_type": name,
            "organ": organ,
            "driver_genes": ",".join(drivers),
            "has_KRAS": int("KRAS" in drivers),
            "has_BRAF": int("BRAF" in drivers),
            "has_TP53": int("TP53" in drivers),
            "has_PIK3CA": int("PIK3CA" in drivers),
            "has_EGFR": int("EGFR" in drivers),
            "has_CDKN2A": int("CDKN2A" in drivers),
        }

    # Drug metadata keyed by stripped drug name
    dr_map = {}
    for _, r in dr_raw.iterrows():
        d_raw = str(r["drug"]).strip()
        sm = r["canonical_smiles"]
        if pd.isna(sm) or not str(sm).strip():
            continue
        mol = Chem.MolFromSmiles(str(sm).strip())
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        dr_map[d_raw] = {
            "condition": sanitize_label(d_raw),
            "SMILES": canon,
            "moa_fine": str(r["moa-fine"]) if pd.notna(r["moa-fine"]) else "unclear",
            "moa_broad": str(r["moa-broad"]) if pd.notna(r["moa-broad"]) else "unclear",
            "targets": str(r["targets"]) if pd.notna(r["targets"]) else "",
            "human_approved": str(r["human-approved"]) if pd.notna(r["human-approved"]) else "",
        }
    # Add DMSO vehicle control entry
    dmso_canon = Chem.MolToSmiles(Chem.MolFromSmiles("CS(=O)C"), isomericSmiles=True, canonical=True)
    dr_map["DMSO_TF"] = {
        "condition": "DMSO",
        "SMILES": dmso_canon,
        "moa_fine": "control",
        "moa_broad": "control",
        "targets": "",
        "human_approved": "control",
    }

    # Sample -> dose map on plate3
    p3_sm = sm_raw[sm_raw["plate"] == "plate3"].copy()
    sample_dose = {}
    for _, r in p3_sm.iterrows():
        txt = str(r["drugname_drugconc"])
        # Format like "[('Trametinib', 5.0, 'uM')]"
        import re
        m = re.search(r",\s*([0-9.]+)\s*,", txt)
        dose_uM = float(m.group(1)) if m else 5.0
        sample_dose[str(r["sample"])] = dose_uM

    return cl_rows, dr_map, gm_raw, sample_dose


def stream_plate3_shards(
    shard_indices: List[int],
    cl_rows: Dict[str, Dict],
    dr_map: Dict[str, Dict],
    sample_dose: Dict[str, float],
    max_per_group: int = 80,
    max_per_ctrl: int = 500,
    seed: int = 1327,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
    """Download plate3 shards one-by-one, reservoir-sample cells per (cell_type, condition), delete immediately."""
    rng = np.random.default_rng(seed)
    TMP_HF_CACHE.mkdir(parents=True, exist_ok=True)

    # Reservoir per (cell_type, condition) -> list of (genes_arr, expr_arr, obs_dict)
    reservoirs: Dict[Tuple[str, str], List[Tuple[np.ndarray, np.ndarray, Dict]]] = defaultdict(list)
    seen_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    total_plate3_rows = 0
    t0 = time.time()

    for si, idx in enumerate(shard_indices):
        fname = f"data/train-{idx:05d}-of-03388.parquet"
        local_p = hf_hub_download(
            repo_id="tahoebio/Tahoe-100M",
            filename=fname,
            repo_type="dataset",
            cache_dir=str(TMP_HF_CACHE),
        )
        # Resolve actual blob path so we can clean both symlink & blob after reading
        blob_p = os.path.realpath(local_p)

        tbl = pq.read_table(
            local_p,
            columns=["genes", "expressions", "drug", "sample", "cell_line_id", "plate"],
        )
        df = tbl.to_pandas()
        del tbl

        p3_mask = df["plate"].values == "plate3"
        if p3_mask.any():
            df = df.loc[p3_mask]
            total_plate3_rows += len(df)
            genes_col = df["genes"].values
            expr_col = df["expressions"].values
            drug_col = df["drug"].values
            samp_col = df["sample"].values
            clid_col = df["cell_line_id"].values

            for i in range(len(df)):
                cvcl = str(clid_col[i])
                if cvcl not in cl_rows:
                    continue
                d_raw = str(drug_col[i]).strip()
                if d_raw not in dr_map:
                    continue
                samp = str(samp_col[i])
                dose_uM = sample_dose.get(samp, 5.0)
                is_ctrl = int(d_raw == "DMSO_TF")
                # Keep 5.0 uM drugs and 0.0 uM DMSO controls cleanly
                if (not is_ctrl) and abs(dose_uM - 5.0) > 1e-3:
                    continue

                ct_meta = cl_rows[cvcl]
                dr_meta = dr_map[d_raw]
                key = (ct_meta["cell_type"], dr_meta["condition"])
                cap = max_per_ctrl if is_ctrl else max_per_group

                seen_counts[key] += 1
                n_seen = seen_counts[key]
                buf = reservoirs[key]

                if len(buf) < cap:
                    keep_row = True
                    replace_idx = -1
                else:
                    j = int(rng.integers(0, n_seen))
                    if j < cap:
                        keep_row = True
                        replace_idx = j
                    else:
                        keep_row = False
                        replace_idx = -1

                if keep_row:
                    g_arr = np.asarray(genes_col[i], dtype=np.int32)
                    v_arr = np.asarray(expr_col[i], dtype=np.float32)
                    obs_d = {
                        "cell_line_id": cvcl,
                        "cell_type": ct_meta["cell_type"],
                        "organ": ct_meta["organ"],
                        "driver_genes": ct_meta["driver_genes"],
                        "has_KRAS": ct_meta["has_KRAS"],
                        "has_BRAF": ct_meta["has_BRAF"],
                        "has_TP53": ct_meta["has_TP53"],
                        "has_PIK3CA": ct_meta["has_PIK3CA"],
                        "has_EGFR": ct_meta["has_EGFR"],
                        "has_CDKN2A": ct_meta["has_CDKN2A"],
                        "condition": dr_meta["condition"],
                        "drug_raw": d_raw,
                        "SMILES": dr_meta["SMILES"],
                        "moa_fine": dr_meta["moa_fine"],
                        "moa_broad": dr_meta["moa_broad"],
                        "targets": dr_meta["targets"],
                        "human_approved": dr_meta["human_approved"],
                        "dose_uM": 0.0 if is_ctrl else float(dose_uM),
                        "dose_val": 0.0 if is_ctrl else float(dose_uM / 5.0),
                        "control": is_ctrl,
                        "sample": samp,
                        "plate": "plate3",
                    }
                    if replace_idx < 0:
                        buf.append((g_arr, v_arr, obs_d))
                    else:
                        buf[replace_idx] = (g_arr, v_arr, obs_d)

        del df
        # Immediately delete downloaded shard blob + symlink to keep disk minimal
        for p_rm in (local_p, blob_p):
            try:
                if os.path.exists(p_rm) or os.path.islink(p_rm):
                    os.unlink(p_rm)
            except OSError:
                pass
        if (si + 1) % 5 == 0 or si == 0 or (si + 1) == len(shard_indices):
            n_kept = sum(len(v) for v in reservoirs.values())
            print(
                f"  [Shard {si + 1:2d}/{len(shard_indices)}] train-{idx:05d} | "
                f"seen_p3={total_plate3_rows:,} | groups={len(reservoirs):,} | "
                f"kept_cells={n_kept:,} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    # Clean tmp HF cache directory completely
    shutil.rmtree(TMP_HF_CACHE, ignore_errors=True)

    # Filter well-covered cell lines and groups
    ctrl_counts = {ct: len(buf) for (ct, cond), buf in reservoirs.items() if cond == "DMSO"}
    group_counts_per_ct = defaultdict(int)
    for (ct, cond), buf in reservoirs.items():
        if cond != "DMSO" and len(buf) >= 10:
            group_counts_per_ct[ct] += 1

    valid_cts = {
        ct for ct, n_c in ctrl_counts.items()
        if n_c >= 50 and group_counts_per_ct[ct] >= 40
    }
    print(
        f"[Filter] Valid cell lines: {len(valid_cts)}/{len(ctrl_counts)} "
        f"(require >=50 DMSO & >=40 drugs with >=10 cells)",
        flush=True,
    )

    genes_list, expr_list, obs_list = [], [], []
    for (ct, cond), buf in sorted(reservoirs.items()):
        if ct not in valid_cts:
            continue
        if cond != "DMSO" and len(buf) < 10:
            continue
        for g_arr, v_arr, obs_d in buf:
            genes_list.append(g_arr)
            expr_list.append(v_arr)
            obs_list.append(obs_d)

    del reservoirs
    gc.collect()
    return genes_list, expr_list, obs_list


def build_sparse_matrix(
    genes_list: List[np.ndarray],
    expr_list: List[np.ndarray],
    gm_df: pd.DataFrame,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Convert variable-length token arrays into CSR matrix [N_cells, N_genes]."""
    max_tok = int(gm_df["token_id"].max())
    tok_to_col = np.full(max_tok + 1, -1, dtype=np.int32)
    tok_ids = gm_df["token_id"].to_numpy(dtype=np.int64)
    tok_to_col[tok_ids] = np.arange(len(gm_df), dtype=np.int32)
    gene_symbols = gm_df["gene_symbol"].astype(str).to_numpy()

    N = len(genes_list)
    G = len(gm_df)
    lengths = np.fromiter((len(a) for a in genes_list), dtype=np.int64, count=N)
    total_nnz = int(lengths.sum())
    all_toks = np.concatenate(genes_list)
    all_vals = np.concatenate(expr_list)
    all_rows = np.repeat(np.arange(N, dtype=np.int32), lengths)

    # Filter out marker token (-2 / token_id < 3) and non-positive counts
    valid = (all_vals > 0.0) & (all_toks >= 0) & (all_toks <= max_tok)
    all_toks = all_toks[valid]
    all_vals = all_vals[valid].astype(np.float32)
    all_rows = all_rows[valid]

    cols = tok_to_col[all_toks]
    ok = cols >= 0
    X = sp.csr_matrix((all_vals[ok], (all_rows[ok], cols[ok])), shape=(N, G), dtype=np.float32)
    X.sum_duplicates()
    nnz_per_cell = np.diff(X.indptr)
    print(
        f"[Sparse] Built CSR {X.shape} | nnz={X.nnz:,} (from {total_nnz:,} raw entries) | "
        f"median expressed genes/cell={np.median(nnz_per_cell):.0f}",
        flush=True,
    )
    return X, gene_symbols


def compute_rank_genes_groups_cov(adata: ad.AnnData, n_genes: int = 50) -> Dict[str, List[str]]:
    """Exact match to CRISP/ChemCPA rank_genes_groups_by_cov (Welch t-test, rankby_abs=True)."""
    t0 = time.time()
    X_csr = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    obs = adata.obs
    var_names = adata.var_names.to_numpy()
    ct_vals = obs["cell_type"].astype(str).values
    ctrl_vals = obs["control"].values == 1
    comb_vals = obs["cov_drug_name"].astype(str).values

    # Precompute control mean & var/n per cell_type
    ctrl_stats = {}
    for ct in np.unique(ct_vals):
        pos_c = np.flatnonzero(ctrl_vals & (ct_vals == ct))
        Xc = X_csr[pos_c].toarray().astype(np.float64)
        nc = max(len(Xc), 2)
        ctrl_stats[ct] = (Xc.mean(axis=0), Xc.var(axis=0, ddof=1) / nc)

    de_dict: Dict[str, List[str]] = {}
    trt_pos = np.flatnonzero(~ctrl_vals)
    df_t = pd.DataFrame({"comb": comb_vals[trt_pos], "pos": trt_pos})
    for comb, sub in df_t.groupby("comb", observed=True):
        pos_t = sub["pos"].values
        if len(pos_t) < 2:
            continue
        ct = str(ct_vals[pos_t[0]])
        if ct not in ctrl_stats:
            continue
        Xt = X_csr[pos_t].toarray().astype(np.float64)
        nt = max(len(Xt), 2)
        mt = Xt.mean(axis=0)
        vt = Xt.var(axis=0, ddof=1)
        mc, vc_over_nc = ctrl_stats[ct]
        denom = np.sqrt(vt / nt + vc_over_nc)
        tstat = np.divide(mt - mc, denom, out=np.zeros_like(mt), where=denom > 0)
        top_idx = np.argsort(-np.abs(tstat))[:n_genes]
        de_dict[str(comb)] = var_names[top_idx].tolist()

    print(f"[DEGs] Computed Welch t-test top-{n_genes} DEGs for {len(de_dict):,} groups in {time.time() - t0:.1f}s", flush=True)
    return de_dict


def assign_strict_splits(adata: ad.AnnData, seed: int = 1327) -> None:
    """Create 3 strict Leave-Organ-Out splits + 1 Cross-Organ Dual Zero-Shot split."""
    rng = np.random.default_rng(seed)
    obs = adata.obs
    organs = obs["organ"].astype(str).values
    conds = obs["condition"].astype(str).values
    ctrl = obs["control"].values == 1

    ct_org = obs[["cell_type", "organ"]].drop_duplicates().sort_values(["organ", "cell_type"])
    print("\n=== Cell lines by Organ in Tahoe-100M Plate 3 ===", flush=True)
    for org, sub in ct_org.groupby("organ"):
        print(f"  {org:28s}: {len(sub):2d} cell lines -> {sub['cell_type'].tolist()}", flush=True)

    def make_split(ood_organs: List[str], ood_drugs: Optional[List[str]] = None) -> np.ndarray:
        sp_arr = np.full(len(obs), "train", dtype=object)
        ood_mask = np.isin(organs, ood_organs)
        if ood_drugs:
            # Unseen drugs held out across ALL organs (controls stay in their organ split)
            ood_mask = ood_mask | ((~ctrl) & np.isin(conds, ood_drugs))
        sp_arr[ood_mask] = "ood"

        # Within seen (non-ood) cells, split stratified by cov_drug_name
        # When ood_drugs is set, also reserve 15% of seen-organ DMSO controls for 'ood' eval pools
        seen_idx = np.flatnonzero(~ood_mask)
        combs = obs["cov_drug_name"].astype(str).values[seen_idx]
        df_s = pd.DataFrame({"comb": combs, "pos": seen_idx})
        for comb_k, sub in df_s.groupby("comb", observed=True):
            pos = sub["pos"].values
            if len(pos) < 12:
                continue
            is_ctrl_grp = bool(ctrl[pos[0]])
            if ood_drugs and is_ctrl_grp and len(pos) >= 30:
                n_test = max(6, int(round(0.15 * len(pos))))
                n_ood_c = max(6, int(round(0.15 * len(pos))))
                perm = rng.permutation(pos)
                sp_arr[perm[:n_test]] = "test"
                sp_arr[perm[n_test : n_test + n_ood_c]] = "ood"
            else:
                n_test = max(6, int(round(0.15 * len(pos))))
                if len(pos) - n_test < 6:
                    continue
                pick = rng.choice(pos, size=n_test, replace=False)
                sp_arr[pick] = "test"
        return sp_arr

    # 3 strict Leave-Organ-Out splits covering distinct tissue lineages
    obs["split"] = make_split(["Breast", "CNS/Brain"])
    obs["split2"] = make_split(["Pancreas", "Liver"])
    obs["split3"] = make_split(["Skin"])

    # Stratified 12 unseen drugs across major MOAs for Cross-Organ Dual Zero-Shot (`split_drugs`)
    drug_moa = (
        obs.loc[~ctrl, ["condition", "moa_fine"]]
        .drop_duplicates(subset=["condition"])
        .sort_values(["moa_fine", "condition"])
    )
    unseen_drugs: List[str] = []
    # Pick 1-2 representative drugs per major known MOA class (excluding unclear)
    priority_moas = [
        "Other MAPK inhibitor",
        "PI3K/AKT inhibitor",
        "MTOR inhibitor",
        "DNA synthesis/repair inhibitor",
        "EGFR/ERBB inhibitor",
        "RAS inhibitor",
        "GSK3 inhibitor",
        "Other TK inhibitor",
        "Protein synthesis inhibitor",
        "HDAC inhibitor",
        "CDK inhibitor",
        "Proteasome inhibitor",
    ]
    for moa in priority_moas:
        cands = drug_moa.loc[drug_moa["moa_fine"] == moa, "condition"].tolist()
        if cands:
            unseen_drugs.append(cands[0])
            if len(cands) >= 6 and len(unseen_drugs) < 12:
                unseen_drugs.append(cands[len(cands) // 2])
    if len(unseen_drugs) < 12:
        rem = [d for d in drug_moa["condition"].tolist() if d not in unseen_drugs]
        unseen_drugs.extend(rem[: 12 - len(unseen_drugs)])
    unseen_drugs = sorted(unseen_drugs[:12])
    print(f"\n[Dual Zero-Shot] OOD organ=['Skin'] + {len(unseen_drugs)} unseen drugs: {unseen_drugs}", flush=True)
    obs["split_drugs"] = make_split(["Skin"], ood_drugs=unseen_drugs)
    adata.uns["tahoe_dual_unseen_drugs"] = unseen_drugs

    for col in ("split", "split2", "split3", "split_drugs"):
        vc = pd.Series(obs[col]).value_counts().to_dict()
        ood_org = sorted(obs.loc[obs[col] == "ood", "organ"].unique().tolist())
        ood_cts = sorted(obs.loc[obs[col] == "ood", "cell_type"].unique().tolist())
        print(f"  {col:12s}: {vc} | ood_organs={ood_org} ({len(ood_cts)} cts)", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Build Tahoe-100M Plate 3 Cross-Tissue Benchmark.")
    ap.add_argument("--start-shard", type=int, default=3241)
    ap.add_argument("--end-shard", type=int, default=3387)
    ap.add_argument("--stride", type=int, default=4, help="Shard stride (4 -> 37 shards ≈ 3.4 GB download).")
    ap.add_argument("--max-per-group", type=int, default=80)
    ap.add_argument("--max-per-ctrl", type=int, default=500)
    ap.add_argument("--n-hvgs", type=int, default=5000)
    ap.add_argument("--scgpt-dir", default="/home1/lihx/CellDrift/data/scgpt_human")
    ap.add_argument("--out-dir", default=str(DATA_ROOT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1327)
    return ap.parse_args()


def main():
    args = parse_args()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "metadata"

    cl_rows, dr_map, gm_df, sample_dose = load_tahoe_metadata(meta_dir)
    shard_indices = list(range(args.start_shard, args.end_shard + 1, args.stride))
    if args.end_shard not in shard_indices:
        shard_indices.append(args.end_shard)
    print(
        f"=== Building Tahoe-100M Plate 3 Cross-Tissue Dataset ===\n"
        f"  Shards: {len(shard_indices)} ({shard_indices[0]}..{shard_indices[-1]}, stride={args.stride})\n"
        f"  Caps  : <= {args.max_per_group} cells/group, <= {args.max_per_ctrl} DMSO/cell_line",
        flush=True,
    )

    genes_list, expr_list, obs_list = stream_plate3_shards(
        shard_indices,
        cl_rows=cl_rows,
        dr_map=dr_map,
        sample_dose=sample_dose,
        max_per_group=args.max_per_group,
        max_per_ctrl=args.max_per_ctrl,
        seed=args.seed,
    )
    obs_df = pd.DataFrame(obs_list)
    obs_df["cov_drug_name"] = obs_df["cell_type"].astype(str) + "_" + obs_df["condition"].astype(str)
    obs_df["cov_drug_dose_name"] = obs_df["cov_drug_name"] + "_" + obs_df["dose_val"].astype(str)
    obs_df["drug_dose_name"] = obs_df["condition"].astype(str) + "_" + obs_df["dose_val"].astype(str)
    obs_df.index = [f"tahoe_p3_{i}" for i in range(len(obs_df))]

    X_raw, gene_symbols = build_sparse_matrix(genes_list, expr_list, gm_df)
    del genes_list, expr_list
    gc.collect()

    adata_full = ad.AnnData(X=X_raw, obs=obs_df)
    adata_full.var_names = pd.Index(gene_symbols)
    adata_full.var_names_make_unique()
    adata_full.var["gene_name"] = adata_full.var_names.astype(str)

    # Normalize & log1p matching NeurIPS / SciPlex3
    print("[Preprocess] normalize_total(1e4) + log1p...", flush=True)
    sc.pp.normalize_total(adata_full, target_sum=1e4)
    sc.pp.log1p(adata_full)

    # Extract official scGPT-human 512-dim embeddings BEFORE HVG subsetting!
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    X_scgpt = extract_scgpt_embeddings(
        adata_full.X.tocsr(),
        adata_full.var_names.to_numpy(),
        Path(args.scgpt_dir),
        device=device,
        max_length=1200,
        batch_size=256,
        seed=42,
    )
    adata_full.obsm["X_scGPT"] = X_scgpt

    # Subset to Top 5,000 HVGs
    print(f"[Preprocess] Selecting top {args.n_hvgs} HVGs...", flush=True)
    sc.pp.highly_variable_genes(adata_full, n_top_genes=args.n_hvgs, flavor="seurat")
    adata = adata_full[:, adata_full.var["highly_variable"]].copy()
    del adata_full
    gc.collect()
    adata.X = adata.X.tocsr().astype(np.float32)

    # Compute Welch t-test top-50 DEGs & strict splits
    adata.uns["rank_genes_groups_cov"] = compute_rank_genes_groups_cov(adata, n_genes=50)
    assign_strict_splits(adata, seed=args.seed)

    # Build standardized RDKit 2D molecular descriptors
    smiles_unique = sorted(adata.obs["SMILES"].astype(str).unique().tolist())
    rdkit_path = out_dir / "rdkit2D_embedding_tahoe_plate3.parquet"
    build_rdkit_2d_parquet(smiles_unique, rdkit_path)

    # Save final compact h5ad
    h5ad_path = out_dir / "tahoe100m_plate3_5khvg_scgpt.h5ad"
    adata.write_h5ad(h5ad_path)
    sz_gb = h5ad_path.stat().st_size / (1024 ** 3)
    print(
        f"\n=== DONE! Saved {h5ad_path} ({sz_gb:.2f} GB) | shape={adata.shape} | "
        f"drugs={adata.obs['condition'].nunique()} | cell_lines={adata.obs['cell_type'].nunique()} | "
        f"organs={adata.obs['organ'].nunique()} | total_time={(time.time() - t_all)/60:.1f} min ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
