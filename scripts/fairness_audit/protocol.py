"""Shared H5AD split contract. Also imported by the torch-free CellFlow process."""

import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "baselines_native"


def contract(adata, cfg, dataset, split, seed):
    def field(name):
        return cfg[name] if isinstance(cfg, dict) else getattr(cfg, name)

    obs = adata.obs
    labels = obs[split].astype(str).to_numpy()
    if not set(labels) <= {"train", "test", "ood"} or not {"train", "ood"} <= set(labels):
        raise ValueError(f"Unknown or incomplete labels in {split}: {np.unique(labels)}")
    if (
        not obs[field("control_key")].isin([0, 1]).all()
        or not np.isfinite(obs[field("dose_key")].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Invalid control indicator or dose")
    ctrl = obs[field("control_key")].to_numpy() == 1
    types = obs[field("celltype_key")].astype(str).to_numpy()
    tr = labels == "train"
    held = sorted(set(types[labels == "ood"]) - set(types[tr & ~ctrl]))
    train = np.flatnonzero(tr & ~np.isin(types, held))
    if not len(train) or not ctrl[train].any() or ctrl[train].all():
        raise ValueError("Missing eligible training cells or controls")
    digest = hashlib.sha256()
    for values in (
        adata.var_names,
        obs.index,
        labels,
        types,
        *(obs[field(k)] for k in ("perturbation_key", "pc_cov", "pert_category", "smiles_key")),
    ):
        digest.update(json.dumps(list(map(str, values)), separators=(",", ":")).encode())
    for arr in (ctrl.astype("u1"), obs[field("dose_key")].to_numpy(dtype="<f8"), train.astype("<i8")):
        digest.update(arr.tobytes())
    return train, dict(
        dataset=dataset,
        split=split,
        data_seed=int(seed),
        split_sha256=digest.hexdigest(),
        n_train=len(train),
        n_removed=int(tr.sum() - len(train)),
        held_out=held,
        n_ood=int((labels == "ood").sum()),
        n_test=int((labels == "test").sum()),
    )


def verify(expected, actual):
    if expected != actual:
        raise ValueError("Data split, seed or row order mismatch. Do not reuse this artifact.")


def repo_info(repo):
    repo = Path(repo).resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    return dict(
        path=str(repo),
        commit=git("rev-parse", "HEAD"),
        changes=git("diff", "HEAD", "--name-only", "--", "*.py", "*.yaml").splitlines(),
    )


def doser_type(payload):
    if "doser_type" in payload:
        return payload["doser_type"]
    if any(k.startswith("dosers.network.") for k in payload["state_dict"]):
        return "amortized"
    raise ValueError("Checkpoint must specify doser_type; sigmoid variants are ambiguous.")


def condition(drug, dose):
    return str(drug), float(dose)
