"""Dataset loading, strict zero-shot sampling (zero OOD control leakage), centroids, and train-only PCA."""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import linear_sum_assignment
from sklearn.utils.extmath import randomized_svd


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    control_key: str
    celltype_key: str
    pc_cov: str
    pert_category: str
    perturbation_key: str
    dose_key: str
    smiles_key: str
    degs_key: str
    fm_key: str
    additive_key: str
    ctrl_drug_name: str
    default_h5ad: str
    default_drug_emb: str


DATASET_PRESETS: Dict[str, DatasetConfig] = {
    "neurips": DatasetConfig(
        name="neurips",
        control_key="neg_control",
        celltype_key="cell_type",
        pc_cov="type_donor",
        pert_category="cov_drug_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="condition",
        ctrl_drug_name="DMSO",
        default_h5ad="nips_pp_scFM_resplit.h5ad",
        default_drug_emb="rdkit2D_embedding_lincs_nips.parquet",
    ),
    "sciplex3": DatasetConfig(
        name="sciplex3",
        control_key="control",
        celltype_key="cell_type",
        pc_cov="cell_type",
        pert_category="cov_drug_dose_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="drug_dose_name",
        ctrl_drug_name="control",
        default_h5ad="sciplex3_pp_hvgenes_scFM_resplit.h5ad",
        default_drug_emb="embeddings_lincs_sciplex3.parquet",
    ),
    "tahoe_plate3": DatasetConfig(
        name="tahoe_plate3",
        control_key="control",
        celltype_key="cell_type",
        pc_cov="cell_type",
        pert_category="cov_drug_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="condition",
        ctrl_drug_name="DMSO",
        default_h5ad="tahoe100m_plate3_5khvg_scgpt.h5ad",
        default_drug_emb="rdkit2D_embedding_tahoe_plate3.parquet",
    ),
    "tahoe_clean3": DatasetConfig(
        name="tahoe_clean3",
        control_key="control",
        celltype_key="plate_cell_type",
        pc_cov="plate_cell_type",
        pert_category="cov_drug_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="condition",
        ctrl_drug_name="DMSO",
        default_h5ad="tahoe100m_clean3_5khvg_scgpt.h5ad",
        default_drug_emb="rdkit2D_embedding_tahoe5.parquet",
    ),
    "tahoe_rep": DatasetConfig(
        name="tahoe_rep",
        control_key="control",
        celltype_key="plate_cell_type",
        pc_cov="plate_cell_type",
        pert_category="cov_drug_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="condition",
        ctrl_drug_name="DMSO",
        default_h5ad="tahoe100m_rep_p6p14_5khvg_scgpt.h5ad",
        default_drug_emb="rdkit2D_embedding_tahoe5.parquet",
    ),
    "tahoe_crossplate": DatasetConfig(
        name="tahoe_crossplate",
        control_key="control",
        celltype_key="plate_cell_type",
        pc_cov="plate_cell_type",
        pert_category="cov_drug_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="condition",
        ctrl_drug_name="DMSO",
        default_h5ad="tahoe100m_crossplate_5khvg_scgpt.h5ad",
        default_drug_emb="rdkit2D_embedding_tahoe5.parquet",
    ),
    "gbm": DatasetConfig(
        name="gbm",
        control_key="control",
        celltype_key="donor",
        pc_cov="donor",
        pert_category="donor_drug_name",
        perturbation_key="condition",
        dose_key="dose_val",
        smiles_key="SMILES",
        degs_key="rank_genes_groups_cov",
        fm_key="X_scGPT",
        additive_key="condition",
        ctrl_drug_name="DMSO",
        default_h5ad="gbm_hvgenes_scFM_resplit_csr32.h5ad",
        default_drug_emb="embeddings_lincs_gbm_sci_nips.parquet",
    ),
}


def canonicalize_smiles(smiles: str) -> str:
    """Convert SMILES string to RDKit canonical isomeric SMILES."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return str(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def build_drug_vocab(drug_names: np.ndarray) -> Tuple[List[str], Dict[str, int]]:
    """Build deterministic sorted drug vocabulary and name-to-index lookup."""
    unique_drugs = sorted(set(str(d) for d in drug_names))
    d2i = {name: idx for idx, name in enumerate(unique_drugs)}
    return unique_drugs, d2i


def build_drug_fingerprints(
    adata: sc.AnnData,
    d2i: Dict[str, int],
    cfg: DatasetConfig,
    radius: int = 2,
    n_bits: int = 1024,
    include_fcfp: bool = True,
) -> torch.Tensor:
    """Build deterministic multi-view Morgan fingerprints [num_drugs, fp_dim] from SMILES.

    Concatenates ECFP4 (atomic connectivity/scaffold) and FCFP4 (pharmacophore features)
    so the drug encoder generalizes across both shared-scaffold analogs and novel scaffolds.
    Control vehicle entries are set to zero.
    """
    obs_pairs = adata.obs[[cfg.perturbation_key, cfg.smiles_key]].drop_duplicates(
        subset=[cfg.perturbation_key]
    )
    name_to_smiles = {
        str(row[cfg.perturbation_key]): str(row[cfg.smiles_key])
        for _, row in obs_pairs.iterrows()
    }
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fcfp_gen = (
        rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=n_bits,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        if include_fcfp
        else None
    )
    fp_dim = n_bits * (2 if include_fcfp else 1)
    mat = np.zeros((len(d2i), fp_dim), dtype=np.float32)
    ctrl_name = str(cfg.ctrl_drug_name)
    for name, idx in d2i.items():
        if name == ctrl_name:
            continue
        sm = name_to_smiles.get(name, "")
        mol = Chem.MolFromSmiles(sm) if sm else None
        if mol is None:
            continue
        v1 = ecfp_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        if include_fcfp and fcfp_gen is not None:
            v2 = fcfp_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
            mat[idx] = np.concatenate([v1, v2], axis=0)
        else:
            mat[idx] = v1
    return torch.from_numpy(mat)


def get_train_drug_ids(sampler: "StrictZeroShotSampler") -> List[int]:
    """Return sorted non-control drug indices strictly present in the training sampler."""
    return sorted({int(g["drug_idx"]) for g in sampler.groups if not g["is_ctrl"]})


def load_dataset_and_drugs(
    h5ad_path: str,
    drug_parquet_path: str,
    perturbation_key: str = "condition",
    smiles_key: str = "SMILES",
) -> Tuple[sc.AnnData, Dict[str, int], torch.Tensor]:
    """Load AnnData and aligned molecular descriptor matrix indexed by drug ID."""
    t0 = time.time()
    adata = sc.read_h5ad(h5ad_path)
    unique_drugs, d2i = build_drug_vocab(adata.obs[perturbation_key].values)

    obs_pairs = adata.obs[[perturbation_key, smiles_key]].drop_duplicates(subset=[perturbation_key])
    name_to_raw = {
        str(row[perturbation_key]): str(row[smiles_key])
        for _, row in obs_pairs.iterrows()
    }
    name_to_canon = {
        d: canonicalize_smiles(raw_s)
        for d, raw_s in name_to_raw.items()
    }

    emb_df = pd.read_parquet(drug_parquet_path)
    idx_set = set(emb_df.index)
    resolved_keys: List[str] = []
    missing_pos: List[Tuple[int, str]] = []
    for i, d in enumerate(unique_drugs):
        c_s = name_to_canon[d]
        r_s = name_to_raw[d]
        if c_s in idx_set:
            resolved_keys.append(c_s)
        elif r_s in idx_set:
            resolved_keys.append(r_s)
        else:
            resolved_keys.append(c_s)
            missing_pos.append((i, c_s))
    if missing_pos:
        parq_canon = {canonicalize_smiles(str(k)): k for k in emb_df.index}
        for i, c_s in missing_pos:
            if c_s in parq_canon:
                resolved_keys[i] = parq_canon[c_s]

    drug_emb = torch.tensor(emb_df.loc[resolved_keys].values, dtype=torch.float32)
    print(
        "Loaded %s (cells=%d, genes=%d, drugs=%d) in %.1fs"
        % (h5ad_path, adata.shape[0], adata.shape[1], len(unique_drugs), time.time() - t0),
        flush=True,
    )
    return adata, d2i, drug_emb


def infer_ood_cell_types(adata: sc.AnnData, cfg: DatasetConfig, split_key: str) -> set:
    """Return unseen (OOD) cell types: present in 'ood' with zero treated cells in 'train'.

    Matches classic cell-type splits (`split`, `split2`, `split3`) identically and also handles
    dual zero-shot splits (`split_drugs*`) where seen cell types appear in `ood` under unseen drugs.
    """
    sp_vals = adata.obs[split_key].astype(str).values
    ctrl_vals = adata.obs[cfg.control_key].values == 1
    ct_vals = adata.obs[cfg.celltype_key].astype(str).values
    ood_all_cts = set(np.unique(ct_vals[sp_vals == "ood"]).tolist())
    train_trt_cts = set(np.unique(ct_vals[(sp_vals == "train") & (~ctrl_vals)]).tolist())
    return ood_all_cts - train_trt_cts


class StrictZeroShotSampler:
    """
    Group-balanced single-cell perturbation sampler enforcing STRICT zero-shot evaluation:
    when strict_ood=True (default), ALL cells belonging to OOD cell types—including leaked
    control cells present in official split columns—are removed from the training pools.

    Also computes:
      - auto_tau0: median weighted signal energy across training groups for scale-invariant
        mean-shift normalization across datasets with vastly different expression scales.
      - Mini-batch Hungarian linear-sum assignment OT coupling between control and treated cells.
    """

    def __init__(
        self,
        adata: sc.AnnData,
        drug_name_to_idx: Dict[str, int],
        cfg: DatasetConfig,
        split_key: str = "split",
        strict_ood: bool = True,
        seed: int = 1327,
    ):
        self.rng = np.random.default_rng(seed)
        self.X_csr = adata.X.tocsr() if sp.issparse(adata.X) else adata.X
        self.FM = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
        obs = adata.obs
        var_names = adata.var_names
        de_genes = adata.uns[cfg.degs_key]
        G = adata.shape[1]

        sp_vals = obs[split_key].values
        ctrl_vals = obs[cfg.control_key].values == 1
        ct_vals = obs[cfg.celltype_key].values
        pc_vals = obs[cfg.pc_cov].values
        comb_vals = obs[cfg.pert_category].values
        drug_vals = obs[cfg.perturbation_key].values
        dose_vals = obs[cfg.dose_key].values

        ood_cts = infer_ood_cell_types(adata, cfg, split_key)
        print("[%s | %s] OOD cell types: %s | strict_ood=%s" % (cfg.name, split_key, sorted(ood_cts), strict_ood), flush=True)

        # Control pools per covariate (e.g., type_donor on NeurIPS, cell_type on SciPlex3)
        self.ctrl_pools = {}
        tr_ctrl_mask = (sp_vals == "train") & ctrl_vals
        for pc in np.unique(pc_vals[tr_ctrl_mask]):
            pos = np.where(tr_ctrl_mask & (pc_vals == pc))[0]
            if len(pos) < 5:
                continue
            ct = str(ct_vals[pos[0]])
            if strict_ood and ct in ood_cts:
                continue
            X_c = self.X_csr[pos].toarray().astype(np.float32) if sp.issparse(self.X_csr) else np.asarray(self.X_csr[pos], dtype=np.float32)
            self.ctrl_pools[str(pc)] = {
                "X": X_c,
                "FM": self.FM[pos].copy(),
                "mean": X_c.mean(axis=0),
                "cell_type": ct,
            }

        # Treated groups keyed by (pc_cov, pert_category)
        tr_pos = np.where((sp_vals == "train") & (~ctrl_vals))[0]
        df_tr = pd.DataFrame({
            "pc": pc_vals[tr_pos].astype(str),
            "comb": comb_vals[tr_pos].astype(str),
            "pos": tr_pos,
        })

        self.groups = []
        deg_cache: Dict[str, np.ndarray] = {}
        sig_energies: List[float] = []

        for (pc, comb), sub in df_tr.groupby(["pc", "comb"], observed=True):
            if pc not in self.ctrl_pools or len(sub) < 5:
                continue
            if comb not in de_genes:
                continue
            if comb not in deg_cache:
                deg_cache[comb] = np.where(var_names.isin(np.array(de_genes[comb])))[0]
            idx_de = deg_cache[comb]
            if len(idx_de) < 2:
                continue
            pos = sub["pos"].values
            drug = str(drug_vals[pos[0]])
            if drug not in drug_name_to_idx:
                continue
            dose = float(dose_vals[pos[0]])
            X_t = self.X_csr[pos].toarray().astype(np.float32) if sp.issparse(self.X_csr) else np.asarray(self.X_csr[pos], dtype=np.float32)
            mu_t = X_t.mean(axis=0)
            mu_c = self.ctrl_pools[pc]["mean"]
            diff_sq = (mu_t - mu_c) ** 2
            sig_e = 0.5 * float(diff_sq.mean()) + 0.5 * float(diff_sq[idx_de].mean())
            sig_energies.append(sig_e)
            self.groups.append({
                "pc": pc,
                "drug": drug,
                "drug_idx": int(drug_name_to_idx[drug]),
                "dose": dose,
                "idx_de": idx_de,
                "X": X_t,
                "mean": mu_t,
                "is_ctrl": False,
            })

        self.auto_tau0 = float(np.median(sig_energies)) if sig_energies else 0.1

        # Add identity control groups so unperturbed cells map cleanly to zero drift
        ctrl_idx = int(drug_name_to_idx[cfg.ctrl_drug_name])
        ctrl_dose = float(dose_vals[np.where(ctrl_vals)[0][0]])
        for pc, cp in self.ctrl_pools.items():
            if len(cp["X"]) >= 10:
                self.groups.append({
                    "pc": pc,
                    "drug": cfg.ctrl_drug_name,
                    "drug_idx": ctrl_idx,
                    "dose": ctrl_dose,
                    "idx_de": np.arange(min(50, G)),
                    "X": cp["X"],
                    "mean": cp["mean"],
                    "is_ctrl": True,
                })

        print(
            "  Prepared %d training groups across %d strict ctrl pools | auto_tau0=%.5f"
            % (len(self.groups), len(self.ctrl_pools), self.auto_tau0),
            flush=True,
        )

    def sample_batch(
        self,
        n_groups: int = 8,
        cells_per_group: int = 24,
        do_ot_coupling: bool = True,
        device: torch.device = torch.device("cuda"),
    ) -> List[Dict[str, torch.Tensor]]:
        chosen = self.rng.choice(len(self.groups), size=n_groups, replace=(len(self.groups) < n_groups))
        batch_list = []
        for gi in chosen:
            g = self.groups[gi]
            cp = self.ctrl_pools[g["pc"]]
            idx_t = self.rng.choice(len(g["X"]), size=cells_per_group, replace=(len(g["X"]) < cells_per_group))
            idx_c = self.rng.choice(len(cp["X"]), size=cells_per_group, replace=(len(cp["X"]) < cells_per_group))
            x0 = cp["X"][idx_c]
            e0 = cp["FM"][idx_c]
            x1 = g["X"][idx_t]

            if do_ot_coupling and (not g["is_ctrl"]):
                x0_sq = np.sum(x0 * x0, axis=1, keepdims=True)
                x1_sq = np.sum(x1 * x1, axis=1, keepdims=True).T
                cost = np.maximum(x0_sq + x1_sq - 2.0 * (x0 @ x1.T), 0.0)
                _, col_ind = linear_sum_assignment(cost)
                x1 = x1[col_ind]

            batch_list.append({
                "x0": torch.from_numpy(x0).to(device),
                "e0": torch.from_numpy(e0).to(device),
                "x1": torch.from_numpy(x1).to(device),
                "mu_true": torch.from_numpy(g["mean"]).to(device),
                "mu_ctrl": torch.from_numpy(cp["mean"]).to(device),
                "drug_idx": torch.full((cells_per_group,), g["drug_idx"], dtype=torch.long, device=device),
                "dose": torch.full((cells_per_group,), g["dose"], dtype=torch.float32, device=device),
                "is_ctrl": torch.full((cells_per_group,), 1 if g["is_ctrl"] else 0, dtype=torch.long, device=device),
                "idx_de": torch.from_numpy(g["idx_de"]).long().to(device),
                "is_ctrl_flag": g["is_ctrl"],
            })
        return batch_list


def compute_manifold_centroids(
    adata: sc.AnnData,
    cfg: DatasetConfig,
    split_key: str = "split",
    strict_ood: bool = True,
) -> torch.Tensor:
    """Compute L2-normalized foundation-model centroids strictly over seen training cell types."""
    sp_vals = adata.obs[split_key].values
    ctrl = adata.obs[cfg.control_key].values == 1
    cts = adata.obs[cfg.celltype_key].values
    fm = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)

    ood_cts = infer_ood_cell_types(adata, cfg, split_key) if strict_ood else set()
    centroids = []
    for ct in sorted(np.unique(cts[sp_vals == "train"])):
        if ct in ood_cts:
            continue
        pos = np.where((sp_vals == "train") & ctrl & (cts == ct))[0]
        if len(pos) < 5:
            continue
        c = fm[pos].mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-8)
        centroids.append(c)
    return torch.tensor(np.stack(centroids, axis=0), dtype=torch.float32)


def fit_train_pca(
    adata: sc.AnnData,
    cfg: DatasetConfig,
    split_key: str = "split",
    rank: int = 128,
    max_cells: int = 30000,
    strict_ood: bool = True,
    seed: int = 1327,
) -> torch.Tensor:
    """Fit orthonormal PCA co-expression subspace U [G, rank] strictly on seen training cells."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sp_vals = adata.obs[split_key].values
    cts = adata.obs[cfg.celltype_key].values
    ood_cts = infer_ood_cell_types(adata, cfg, split_key) if strict_ood else set()

    pos = np.where((sp_vals == "train") & (~np.isin(cts, list(ood_cts))))[0]
    if len(pos) > max_cells:
        pos = rng.choice(pos, size=max_cells, replace=False)

    X_sub = adata.X[pos].toarray().astype(np.float32) if sp.issparse(adata.X) else np.asarray(adata.X[pos], dtype=np.float32)
    X_sub = X_sub - X_sub.mean(axis=0, keepdims=True)
    _, _, Vt = randomized_svd(X_sub, n_components=rank, n_iter=4, random_state=seed)
    basis = torch.tensor(Vt.T.copy(), dtype=torch.float32)
    print("  Fitted strict train-only PCA basis %s in %.1fs" % (tuple(basis.shape), time.time() - t0), flush=True)
    return basis
