"""CellDrift: Manifold-Gated Decoupled Mean-Subspace Transport for Strict Zero-Shot Perturbation Prediction."""

from celldrift.transport import exact_mean_transport
from celldrift.model import CellDriftModel, SinusoidalTimeEmbedding
from celldrift.data import (
    DatasetConfig,
    DATASET_PRESETS,
    StrictZeroShotSampler,
    build_drug_fingerprints,
    canonicalize_smiles,
    get_train_drug_ids,
    load_dataset_and_drugs,
    compute_manifold_centroids,
    fit_train_pca,
)
from celldrift.trainer import TrainConfig, CellDriftTrainer
from celldrift.metrics import PerturbationEvaluator, CleanDEGAuditor, safe_pearson, safe_spearman, safe_r2

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "exact_mean_transport",
    "CellDriftModel",
    "SinusoidalTimeEmbedding",
    "DatasetConfig",
    "DATASET_PRESETS",
    "StrictZeroShotSampler",
    "build_drug_fingerprints",
    "canonicalize_smiles",
    "get_train_drug_ids",
    "load_dataset_and_drugs",
    "compute_manifold_centroids",
    "fit_train_pca",
    "TrainConfig",
    "CellDriftTrainer",
    "PerturbationEvaluator",
    "CleanDEGAuditor",
    "safe_pearson",
    "safe_spearman",
    "safe_r2",
]
