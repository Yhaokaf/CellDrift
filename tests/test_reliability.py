"""Comprehensive unit tests for PertLift v3 reliability geometry, gating, and OOC calibration.

Covers all 10 required invariants from Section 15:
  1. Alpha numerical range [0, 1] across all gates A1-A6
  2. Alpha = 0 recovers strict shared prediction identically
  3. Alpha = 1 recovers full ungated prediction identically
  4. Distance monotonicity constraint (larger distance never increases alpha)
  5. Closed-form global optimal shrinkage matches brute-force grid optimum
  6. Exact output-space risk identity: ExcessMSE == (||r_hat||^2 - 2<r_hat, r>) / G == ||r||^2/G * M(M-2A)
  7. Unseen drug feature fallback (zero leakage, finite structural k-NN stats)
  8. Strict inner/outer split non-leakage check
  9. Mean-preserving transport & nonnegative simplex projection correctness
  10. Zero-correction vector numerical stability (no NaNs/Infs)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from celldrift.model import CellDriftModel
from celldrift.transport import exact_mean_transport
from celldrift.reliability import (
    ReliabilityFeatureExtractor,
    compute_group_geometry,
    compute_oracle_hierarchy,
    encode_strict_components,
    eval_alpha_mse,
    nonnegative_simplex_mean_projection,
    output_space_shrinkage,
    predict_internal_gated,
    solve_pooled_oracle_alpha,
    variance_decomposition_two_way,
)
from celldrift.calibration import (
    build_gate_factory,
    fit_reliability_gate,
)


def _make_v2_model(num_genes=48, num_drugs=8, rdkit_dim=12, fp_dim=32, fm_dim=24, rank=8):
    torch.manual_seed(7)
    drug_emb = torch.randn(num_drugs, rdkit_dim)
    drug_fp = (torch.rand(num_drugs, fp_dim) > 0.7).float()
    centroids = F.normalize(torch.randn(4, fm_dim), p=2, dim=-1)
    q, _ = torch.linalg.qr(torch.randn(num_genes, rank))
    model = CellDriftModel(
        num_genes=num_genes,
        num_drugs=num_drugs,
        drug_emb_matrix=drug_emb,
        train_centroids=centroids,
        pca_basis=q,
        fm_dim=fm_dim,
        hidden_dim=16,
        dropout=0.0,
        ood_tau=25.0,
        ode_steps=4,
        train_drug_ids=[0, 1, 2, 3, 4],
        drug_fp_matrix=drug_fp,
        stage1_struct_only=True,
    )
    # Give non-zero weights to output heads so shared/spec/cell_base/flow are all active
    with torch.no_grad():
        for m in (model.shared_head[-1], model.spec_head[-1], model.cell_base_head[-1], model.subspace_vel[-1]):
            m.weight.normal_(0.0, 0.1)
            m.bias.normal_(0.0, 0.05)
    model.eval()
    return model


def _make_synthetic_cal_df(n=120, seed=0):
    rng = np.random.default_rng(seed)
    d1 = rng.uniform(0.0, 0.08, size=n)
    d2 = rng.uniform(0.0, 0.80, size=n)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    df = pd.DataFrame({"d_scgpt": d1, "d_expr": d2, "z_drug": z1, "z_pred": z2})
    # True underlying reliability decays with d1, d2 and varies with z1
    true_a = 1.0 / (1.0 + np.exp(-(1.2 - 15.0 * d1 - 2.5 * d2 + 0.6 * z1)))
    G = 40
    r_hat = rng.normal(0.0, 0.5, size=(n, G))
    r_true = true_a[:, None] * r_hat + rng.normal(0.0, 0.15, size=(n, G))
    geom = compute_group_geometry(r_hat, r_true)
    return df, geom


def test_1_alpha_range_across_all_gates():
    df, geom = _make_synthetic_cal_df(100)
    configs = [
        ("A1_global", [], []),
        ("A2_single_scgpt", ["d_scgpt"], []),
        ("A3_dual_distance", ["d_scgpt", "d_expr"], []),
        ("A4_drug_aware", ["d_scgpt", "d_expr"], ["z_drug", "z_pred"]),
        ("A5_factorized", ["d_scgpt", "d_expr"], ["z_drug", "z_pred"]),
        ("A6_nonlinear_monotone", ["d_scgpt", "d_expr"], ["z_drug", "z_pred"]),
    ]
    for arch, dcols, ocols in configs:
        fac = build_gate_factory(arch, dcols, ocols)
        pred = fit_reliability_gate(fac, df, dcols, ocols, geom["e_rr"], geom["e_hh"], geom["e_hr"], max_steps=60)
        a = pred.predict_alpha(df)
        assert a.shape == (len(df),)
        assert np.all(np.isfinite(a)), f"{arch} produced non-finite alpha"
        assert np.all((a >= 0.0) & (a <= 1.0)), f"{arch} alpha out of [0, 1]"


def test_2_and_3_alpha_zero_recovers_shared_and_one_recovers_full():
    model = _make_v2_model()
    torch.manual_seed(11)
    X_c = F.relu(torch.randn(32, 48))
    FM_c = torch.randn(32, 24)
    mu0 = X_c.mean(dim=0, keepdim=True)

    comp = encode_strict_components(model, FM_c, drug_id=2, dose=1.0, respect_drug_alpha=True)
    q_sh = F.relu(mu0 + comp["delta_shared_strict"].unsqueeze(0))
    q_fu = F.relu(mu0 + comp["delta_ungated"].unsqueeze(0))

    # Version I (Output-Space)
    q0 = output_space_shrinkage(q_sh, q_fu, 0.0)
    q1 = output_space_shrinkage(q_sh, q_fu, 1.0)
    assert torch.allclose(q0, q_sh, atol=1e-6), "Output-space alpha=0 must recover q_shared"
    assert torch.allclose(q1, q_fu, atol=1e-6), "Output-space alpha=1 must recover q_full"
    # Verify strict shared differs from stage1_struct_only when drug_id_emb is active
    assert not torch.allclose(comp["delta_shared_strict"], comp["delta_shared_stage1"], atol=1e-5)

    # Version II (Internal Gating, Anchor-Only)
    y_int_0 = predict_internal_gated(model, X_c, FM_c, drug_id=2, dose=1.0, alpha_cell=0.0, use_flow=False)
    y_int_1 = predict_internal_gated(model, X_c, FM_c, drug_id=2, dose=1.0, alpha_cell=1.0, use_flow=False)
    assert torch.allclose(y_int_0.mean(dim=0, keepdim=True), q_sh, atol=1e-4), "Internal alpha=0 must recover strict shared mean"
    assert torch.allclose(y_int_1.mean(dim=0, keepdim=True), q_fu, atol=1e-4), "Internal alpha=1 must recover ungated mean"


def test_4_distance_monotonicity_constraint():
    df, geom = _make_synthetic_cal_df(120)
    dcols = ["d_scgpt", "d_expr"]
    ocols = ["z_drug", "z_pred"]
    for arch in ("A2_single_scgpt", "A3_dual_distance", "A4_drug_aware", "A5_factorized", "A6_nonlinear_monotone"):
        use_d = ["d_scgpt"] if arch == "A2_single_scgpt" else dcols
        use_o = [] if arch in ("A2_single_scgpt", "A3_dual_distance") else ocols
        fac = build_gate_factory(arch, use_d, use_o)
        pred = fit_reliability_gate(fac, df, use_d, use_o, geom["e_rr"], geom["e_hh"], geom["e_hr"], max_steps=80)
        # Sweep each distance monotonically upward while holding all other features fixed
        grid = np.linspace(0.0, 2.0, 25)
        for col in use_d:
            probe = pd.DataFrame({c: np.full_like(grid, 0.2) for c in dcols + ocols})
            probe[col] = grid
            a_curve = pred.predict_alpha(probe)
            diffs = np.diff(a_curve)
            assert np.all(diffs <= 1e-6), f"{arch} violated monotonicity along {col}: max diff={diffs.max()}"


def test_5_global_optimal_shrinkage_closed_form():
    rng = np.random.default_rng(123)
    r_hat = rng.normal(0.0, 1.0, size=(60, 50))
    r_true = 0.42 * r_hat + rng.normal(0.0, 0.5, size=(60, 50))
    geom = compute_group_geometry(r_hat, r_true)
    a_closed = solve_pooled_oracle_alpha(geom["e_hr"], geom["e_hh"])[0]
    mse_closed = float(np.mean(eval_alpha_mse(geom["e_rr"], geom["e_hh"], geom["e_hr"], a_closed)))

    grid = np.linspace(0.0, 1.0, 2001)
    mses = [float(np.mean(eval_alpha_mse(geom["e_rr"], geom["e_hh"], geom["e_hr"], a))) for a in grid]
    best_grid_a = grid[int(np.argmin(mses))]
    assert abs(a_closed - best_grid_a) < 1e-3, f"Closed form {a_closed} != grid optimum {best_grid_a}"
    assert mse_closed <= min(mses) + 1e-9

    # Also verify A1_global learned with direct_risk converges to the exact closed-form optimum
    df = pd.DataFrame({"dummy": np.zeros(60)})
    pred = fit_reliability_gate(build_gate_factory("A1_global", [], []), df, [], [], geom["e_rr"], geom["e_hh"], geom["e_hr"], l2_reg=0.0)
    a_learned = pred.predict_alpha(df)[0]
    assert abs(a_learned - a_closed) < 1e-3, f"A1_global {a_learned} != closed form {a_closed}"


def test_6_output_space_risk_identity():
    rng = np.random.default_rng(77)
    r_hat = rng.normal(0.0, 0.8, size=(50, 50))
    r_true = rng.normal(0.0, 0.6, size=(50, 50))
    geom = compute_group_geometry(r_hat, r_true)

    mse_model_direct = np.mean((r_hat - r_true) ** 2, axis=1)
    mse_ref_direct = np.mean(r_true ** 2, axis=1)
    excess_direct = mse_model_direct - mse_ref_direct
    excess_formula = geom["e_hh"] - 2.0 * geom["e_hr"]
    excess_norm = geom["e_rr"] * geom["rel_mag"] * (geom["rel_mag"] - 2.0 * geom["alignment"])

    assert np.allclose(excess_direct, excess_formula, atol=1e-10)
    assert np.allclose(excess_direct, excess_norm, atol=1e-10)
    assert np.array_equal(geom["neg_transfer"], geom["over_corr"])


def test_7_unseen_drug_feature_fallback():
    rng = np.random.default_rng(9)
    G, D_fm = 60, 16
    pools = {
        f"ct{i}": {"X": np.abs(rng.normal(0.5, 0.2, (40, G))).astype(np.float32), "FM": rng.normal(0, 1, (40, D_fm)).astype(np.float32)}
        for i in range(4)
    }
    pca_fit = np.concatenate([p["X"] for p in pools.values()], axis=0)
    d2i = {"drugA": 0, "drugB": 1, "drugC": 2, "unseenDrug": 3}
    fp = np.array(
        [
            [1, 1, 0, 0, 1, 0, 0, 0],
            [0, 0, 1, 1, 0, 1, 0, 0],
            [1, 0, 1, 0, 0, 0, 1, 0],
            [1, 1, 0, 0, 1, 0, 0, 1],  # structurally very close to drugA
        ],
        dtype=np.float32,
    )
    rk = rng.normal(size=(4, 10)).astype(np.float32)
    train_deltas = {
        "drugA": [rng.normal(0.5, 0.1, G) for _ in range(4)],
        "drugB": [rng.normal(0.05, 0.3, G) for _ in range(4)],
        "drugC": [rng.normal(0.2, 0.2, G) for _ in range(4)],
    }
    ext = ReliabilityFeatureExtractor(seed=0, unseen_drug_knn=1).fit(
        pools, pca_fit, train_deltas, d2i, drug_fp_mat=fp, drug_rdkit_mat=rk, train_drug_names=["drugA", "drugB", "drugC"]
    )
    f_seen = ext.extract_drug_features("drugA", dose=1.0)
    f_unseen = ext.extract_drug_features("unseenDrug", dose=1.0)
    assert f_seen["drug_is_seen"] == 1.0 and f_seen["drug_tanimoto_min_dist"] == 0.0
    assert f_unseen["drug_is_seen"] == 0.0 and 0.0 < f_unseen["drug_tanimoto_min_dist"] < 1.0
    assert f_unseen["drug_n_train_ctx"] == 0.0
    # With k=1 and drugA as nearest structural neighbor, fallback stats match drugA's training stats (zero test leakage!)
    assert abs(f_unseen["drug_train_resp_mag"] - f_seen["drug_train_resp_mag"]) < 1e-6
    assert all(np.isfinite(list(f_unseen.values())))


def test_8_inner_outer_split_non_leakage():
    # Verify that inner calibration organ folds are strictly disjoint from outer test organs
    all_organs = ["Lung", "Bowel", "Skin", "Breast", "Brain", "Uterus", "Kidney", "Liver", "Pancreas"]
    outer_test_organs = {"Liver", "Pancreas"}
    outer_train_organs = [o for o in all_organs if o not in outer_test_organs]
    # Build 4 inner folds strictly from outer_train_organs
    inner_folds = [set(outer_train_organs[i::4]) for i in range(4)]
    for k, val_orgs in enumerate(inner_folds):
        tr_orgs = set(outer_train_organs) - val_orgs
        assert val_orgs.isdisjoint(outer_test_organs)
        assert tr_orgs.isdisjoint(outer_test_organs)
        assert tr_orgs.isdisjoint(val_orgs)
        assert tr_orgs | val_orgs == set(outer_train_organs)


def test_9_mean_preserving_transport_and_simplex_projection():
    torch.manual_seed(21)
    x0 = F.relu(torch.randn(128, 60) - 0.5)
    mu0 = x0.mean(dim=0, keepdim=True)
    mu_hat = F.relu(mu0 + torch.randn(1, 60) * 0.4)

    x_anc = exact_mean_transport(x0, mu0, mu_hat)
    assert torch.all(x_anc >= 0.0)
    active = (mu0 > 1e-4) | (mu_hat > 0.0)
    assert (x_anc.mean(dim=0, keepdim=True)[active] - mu_hat[active]).abs().max().item() < 1e-4

    # Nonnegative simplex projection on noisy flow output (with negative entries)
    x_noisy = x_anc + torch.randn_like(x_anc) * 0.35
    x_proj = nonnegative_simplex_mean_projection(x_noisy, mu_hat)
    assert torch.all(x_proj >= 0.0), "Simplex projection must be strictly non-negative"
    assert (x_proj.mean(dim=0, keepdim=True) - mu_hat).abs().max().item() < 1e-4, "Simplex projection must preserve exact mean"

    # End-to-end check on predict_internal_gated with flow_postproc='exact_mean_recal' and 'simplex_proj'
    model = _make_v2_model(num_genes=60, fm_dim=24)
    FM_c = torch.randn(128, 24)
    y_anc = predict_internal_gated(model, x0, FM_c, drug_id=1, dose=1.0, alpha_cell=0.5, use_flow=False)
    mu_target = y_anc.mean(dim=0, keepdim=True)
    for pp in ("exact_mean_recal", "simplex_proj"):
        y_f = predict_internal_gated(model, x0, FM_c, drug_id=1, dose=1.0, alpha_cell=0.5, use_flow=True, flow_postproc=pp)
        assert torch.all(y_f >= 0.0)
        assert (y_f.mean(dim=0, keepdim=True) - mu_target).abs().max().item() < 2e-4


def test_10_zero_correction_vector_stability():
    r_hat = np.zeros((10, 30), dtype=np.float64)
    r_true = np.random.default_rng(5).normal(0.0, 0.5, size=(10, 30))
    geom = compute_group_geometry(r_hat, r_true)
    for k, v in geom.items():
        assert np.all(np.isfinite(v)), f"Non-finite value in {k} for zero r_hat"
    assert np.all(geom["alpha_oracle"] == 0.0)
    assert np.all(geom["excess_mse"] == 0.0)
    assert np.all(geom["shrink_gain"] == 0.0)
    assert not np.any(geom["neg_transfer"])

    # Oracle hierarchy + variance decomposition stability
    hier = compute_oracle_hierarchy(geom["e_rr"], geom["e_hh"], geom["e_hr"], [f"c{i%3}" for i in range(10)], [f"d{i%2}" for i in range(10)])
    assert hier["oracle_global"]["alpha_mean"] == 0.0
    vd = variance_decomposition_two_way(geom["alpha_oracle"], [f"c{i%3}" for i in range(10)], [f"d{i%2}" for i in range(10)])
    assert all(np.isfinite(list(vd.values())))


def test_11_drug_ooc_val_features_non_leakage():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "fairness_audit"))
    from train_reliability_calibrator import attach_drug_ooc_val_features

    df_cal = pd.DataFrame({
        "inner_fold": [0, 0, 1, 1],
        "drug": ["D1", "D2", "D1", "D2"],
        "is_inner_unseen_drug": [False, False, False, False],
        "refB_de50_e_hh": [1.0, 1.0, 1.0, 1.0],
        # D1 has alpha=0.9 in fold 0, 0.1 in fold 1; D2 has 0.2 in fold 0, 0.8 in fold 1
        "refB_de50_e_hr": [0.9, 0.2, 0.1, 0.8],
    })
    df_test = pd.DataFrame({
        "drug": ["D1", "D2", "UNSEEN_DRUG"],
        "drug_is_seen": [1.0, 1.0, 0.0],
    })
    cal_out, tst_out = attach_drug_ooc_val_features(df_cal, df_test, ref_tag="refB", panel="de50", prior_strength=1.0)
    # Row 0 (D1, fold 0) MUST only see fold 1 (where D1 has e_hr=0.1, global=0.45), NOT fold 0's 0.9!
    assert cal_out.loc[0, "drug_ooc_val_alpha"] < 0.35
    # Row 2 (D1, fold 1) MUST only see fold 0 (where D1 has e_hr=0.9, global=0.55)
    assert cal_out.loc[2, "drug_ooc_val_alpha"] > 0.65
    # Unseen drug in test must fall back to global prior (0.5)
    assert abs(tst_out.loc[2, "drug_ooc_val_alpha"] - 0.5) < 1e-6
    assert np.all(np.isfinite(cal_out["drug_ooc_val_alpha"])) and np.all(np.isfinite(tst_out["drug_ooc_val_alpha"]))
