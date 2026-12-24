"""Unit tests verifying CellDrift mathematical guarantees and end-to-end execution."""

import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from celldrift import CellDriftModel, CellDriftTrainer, TrainConfig, exact_mean_transport


def _make_synthetic_model(num_genes=64, num_drugs=6, rdkit_dim=16, fm_dim=32, rank=12):
    torch.manual_seed(0)
    drug_emb = torch.randn(num_drugs, rdkit_dim)
    centroids = F.normalize(torch.randn(3, fm_dim), p=2, dim=-1)
    q, _ = torch.linalg.qr(torch.randn(num_genes, rank))
    model = CellDriftModel(
        num_genes=num_genes,
        num_drugs=num_drugs,
        drug_emb_matrix=drug_emb,
        train_centroids=centroids,
        pca_basis=q,
        fm_dim=fm_dim,
        hidden_dim=32,
        dropout=0.1,
        ood_tau=25.0,
        ode_steps=4,
    )
    return model


def test_exact_mean_transport_jensen_free_and_nonnegative():
    torch.manual_seed(42)
    # Highly sparse zero-inflated single-cell matrix (80% zeros)
    x0 = F.relu(torch.randn(256, 100) - 0.8)
    mu0 = x0.mean(dim=0, keepdim=True)
    # Mix of strongly repressed, silenced (mu_hat=0), and strongly induced genes
    delta = torch.randn(1, 100) * 0.5
    mu_hat = F.relu(mu0 + delta)

    x_anc = exact_mean_transport(x0, mu0, mu_hat)
    assert torch.all(x_anc >= 0.0), "Transported cells must be strictly non-negative"

    # Exact population mean preservation on genes with positive basal mean or positive induction
    active = (mu0 > 1e-4) | (mu_hat > 0.0)
    mean_err = (x_anc.mean(dim=0, keepdim=True)[active] - mu_hat[active]).abs().max().item()
    assert mean_err < 1e-4, f"Expected exact mean preservation, got max error {mean_err}"

    # Silenced genes (mu_hat == 0) must collapse variance to 0
    silenced = (mu_hat == 0.0).squeeze(0)
    if silenced.any():
        assert x_anc[:, silenced].std(dim=0).max().item() < 1e-6


def test_manifold_alpha_gating_attenuates_distant_lineages():
    model = _make_synthetic_model(fm_dim=32)
    model.eval()
    c0 = model.train_centroids[0:1]
    # Near-manifold cell (identical to centroid) -> alpha == 1.0
    a_near = model.compute_manifold_alpha(c0).item()
    assert abs(a_near - 1.0) < 1e-5

    # Orthogonal distant cell (d_cos == 1.0) -> alpha == exp(-25) << 1e-6
    orth = torch.randn_like(c0)
    for k in range(model.train_centroids.shape[0]):
        ck = model.train_centroids[k : k + 1]
        orth = orth - (orth * ck).sum() * ck
    orth = F.normalize(orth, p=2, dim=-1)
    a_far = model.compute_manifold_alpha(orth).item()
    assert a_far < 1e-6, f"Expected distant lineage alpha << 1e-6, got {a_far}"


def test_strict_gradient_decoupling_between_mean_and_flow_branches():
    model = _make_synthetic_model(num_genes=48, num_drugs=5, fm_dim=32, rank=8)
    model.train()

    batch = []
    for i in range(2):
        x0 = F.relu(torch.randn(12, 48))
        x1 = F.relu(torch.randn(12, 48))
        batch.append({
            "x0": x0,
            "x1": x1,
            "e0": torch.randn(12, 32),
            "mu_ctrl": x0.mean(0),
            "mu_true": x1.mean(0),
            "drug_idx": torch.full((12,), i + 1, dtype=torch.long),
            "dose": torch.ones(12),
            "is_ctrl": torch.zeros(12, dtype=torch.long),
            "idx_de": torch.arange(10, dtype=torch.long),
            "is_ctrl_flag": False,
        })

    delta_hats, v_pred, v_target = model.forward_train(batch, stage1_shared_only=False)

    # Backprop ONLY flow loss -> mean-shift backbone must receive ZERO gradient
    model.zero_grad()
    F.mse_loss(v_pred, v_target).backward()
    for name, p in model.named_parameters():
        if name.startswith(("subspace_vel", "time_emb")):
            assert p.grad is not None
        else:
            assert p.grad is None, f"Gradient leaked from L_sub-flow into mean backbone param: {name}"

    # Backprop ONLY mean loss -> subspace velocity head must receive ZERO gradient
    model.zero_grad()
    delta_hats2, _, _ = model.forward_train(batch, stage1_shared_only=False)
    sum(dh.pow(2).mean() for dh in delta_hats2).backward()
    for name, p in model.named_parameters():
        if name.startswith(("subspace_vel", "time_emb")):
            assert p.grad is None, f"Gradient leaked from L_mean into flow param: {name}"


def test_trainer_predict_and_checkpoint_roundtrip():
    model = _make_synthetic_model(num_genes=40, num_drugs=5, fm_dim=32, rank=8)

    class _DummySampler:
        auto_tau0 = 0.1

        def sample_batch(self, n_groups=4, cells_per_group=8, do_ot_coupling=True, device="cpu"):
            out = []
            for g in range(n_groups):
                x0 = F.relu(torch.randn(cells_per_group, 40, device=device))
                x1 = F.relu(x0 + 0.1)
                out.append({
                    "x0": x0,
                    "x1": x1,
                    "e0": torch.randn(cells_per_group, 32, device=device),
                    "mu_ctrl": x0.mean(0),
                    "mu_true": x1.mean(0),
                    "drug_idx": torch.full((cells_per_group,), g % 5, dtype=torch.long, device=device),
                    "dose": torch.ones(cells_per_group, device=device),
                    "is_ctrl": torch.zeros(cells_per_group, dtype=torch.long, device=device),
                    "idx_de": torch.arange(8, dtype=torch.long, device=device),
                    "is_ctrl_flag": False,
                })
            return out

    trainer = CellDriftTrainer(
        model,
        cfg=TrainConfig(stage1_steps=2, stage2_steps=3, n_groups=4, cells_per_group=8, log_every=5),
        device=torch.device("cpu"),
    )
    stats = trainer.fit(_DummySampler(), run_label="unit-test")
    assert stats["n_params"] > 0

    X_c = np.abs(np.random.randn(20, 40).astype(np.float32))
    FM_c = np.random.randn(20, 32).astype(np.float32)
    y1 = model.predict_pool(X_c, FM_c, drug_id=1, dose=1.0, device=torch.device("cpu"), use_flow=True)
    y_anc = model.predict_pool(X_c, FM_c, drug_id=1, dose=1.0, device=torch.device("cpu"), use_flow=False)
    assert y1.shape == X_c.shape and np.all(y1 >= 0.0)
    assert y_anc.shape == X_c.shape and np.all(y_anc >= 0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = os.path.join(tmpdir, "celldrift_test.pt")
        model.save_checkpoint(ckpt, extra={"tag": "test"})
        loaded, extra = CellDriftModel.from_checkpoint(ckpt, map_location="cpu")
        loaded.eval()
        assert extra["tag"] == "test"
        y2 = loaded.predict_pool(X_c, FM_c, drug_id=1, dose=1.0, device=torch.device("cpu"), use_flow=True)
        assert np.allclose(y1, y2, atol=1e-5)
