"""Metadata, cache and data adapter checks. No model construction or inference."""

from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from build_audit_tables import records
from audit_metrics import comparison_row
from native import seen_conditions, paired_rows
from protocol import contract, verify
from predictors import cellflow_predictor
from run_prnet_v2 import PairedTraining
from run_squidiff_v2 import encode_drug_doses_safe


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            control_key="ctrl",
            celltype_key="type",
            dose_key="dose",
            perturbation_key="drug",
            pc_cov="type",
            pert_category="group",
            smiles_key="smiles",
        )
        obs = pd.DataFrame(
            dict(
                type=list("AABBBAC"),
                ctrl=[1, 0, 1, 1, 0, 1, 0],
                dose=[0, 1, 0, 0, 1, 0, 2],
                drug=list("cDccDcE"),
                smiles=list("ccaacca"),
                group=list("1234567"),
                split=["train"] * 3 + ["ood", "ood", "test", "ood"],
            )
        )
        self.a = SimpleNamespace(obs=obs, var_names=["g1", "g2"])
        self.rows, self.info = contract(self.a, self.cfg, "toy", "split", 1327)
        self.ctx = SimpleNamespace(
            train=self.rows,
            adata=self.a,
            cfg=self.cfg,
            name="test",
            args=SimpleNamespace(split="split", seed=1327),
        )

    def test_strict_and_paired(self):
        np.testing.assert_array_equal(self.rows, [0, 1])
        np.testing.assert_array_equal(paired_rows(self.ctx), [0, 0])
        self.assertEqual(self.info["held_out"], ["B", "C"])
        verify(self.info, contract(self.a, vars(self.cfg), "toy", "split", 1327)[1])

    def test_unseen_pair_fails_before_fit(self):
        with self.assertRaisesRegex(SystemExit, "N/A"):
            seen_conditions(self.ctx)

    def test_squidiff_skips_control_smiles(self):
        drugs = np.array(["control", "DrugA", "control"])
        doses = np.array([0.0, 1.0, 0.0])
        smiles = np.array(["NOT_A_SMILES", "CCO", "NOT_A_SMILES"])
        is_ctrl = np.array([True, False, True])

        def fake_encoder(smis, ds):
            self.assertEqual((smis, ds), (["CCO"], [1.0]))
            return np.full((1, 8), 3.0, dtype=np.float32)

        ids, enc = encode_drug_doses_safe(drugs, doses, smiles, is_ctrl, fake_encoder, num_bits=8)
        np.testing.assert_array_equal(enc[ids[("control", 0.0)]].numpy(), np.zeros(8, dtype=np.float32))
        np.testing.assert_array_equal(enc[ids[("DrugA", 1.0)]].numpy(), np.full(8, 3.0, dtype=np.float32))

    def test_prnet_uses_flags_and_strict_pairs(self):
        self.a.X = np.arange(14, dtype=np.float32).reshape(7, 2)
        self.a.obs.loc[0, "dose"] = 1

        def fake_encoder(smiles, doses, comb_num):
            self.assertEqual((smiles, doses, comb_num), (["c"], [1.0], 1))
            return np.ones((len(smiles), 1024))

        pairs = PairedTraining(self.ctx, fake_encoder)
        sample = pairs.collate([0])
        np.testing.assert_array_equal(sample["features"][0], self.a.X[[0]])
        np.testing.assert_array_equal(sample["features"][1], self.a.X[[1]])
        self.assertEqual(tuple(sample["label"].shape), (1, 1024))
        self.assertEqual(len(pairs.target), 1)

    def test_seed_order_and_dose(self):
        def check(seed=1327):
            with self.assertRaises(ValueError):
                verify(self.info, contract(self.a, self.cfg, "toy", "split", seed)[1])

        check(42)
        self.a.var_names.reverse()
        check()
        self.a.var_names.reverse()
        self.a.obs = self.a.obs.iloc[::-1]
        check()
        self.a.obs = self.a.obs.iloc[::-1].copy()
        self.a.obs.loc[4, "dose"] = 0.5
        check()

    def test_cache_wrong_seed(self):
        metadata = dict(split_info=self.info, upstream={})
        cache = dict(metadata=np.array(json.dumps(metadata)))
        with self.assertRaises(ValueError):
            cellflow_predictor(cache, dict(self.info, data_seed=42))

    def test_dual_never_uses_pooled_scores(self):
        dual = "unseen_ct_unseen_drug"
        pg = pd.DataFrame(
            dict(
                regime=[dual, "seen_ct_unseen_drug"],
                r2score_raw=[-1.0, 1.0],
                cov_frob_err_de=[2.0, 3.0],
                gene_corr_mae_de=[0.1, 0.2],
                var_ratio_de=[0.3, 0.5],
            )
        )
        item = dict(
            split="split_drugs",
            ood=dict(n_groups=2, r2score=0.5),
            ood_by_regime={dual: dict(n=1, r2score=0.0)},
            clean_deg_audit=dict(protocols=dict(upreg_25=dict(p_d_de=0.7))),
        )
        row = comparison_row(item, pg)
        self.assertEqual((row["n_groups"], row["r2_all"], row["r2_all_raw"]), (1, 0.0, -1.0))
        self.assertIsNone(row["up25_pr_delta"])
        with self.assertRaises(ValueError):
            comparison_row(item, pg.iloc[1:])

    def test_matched_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b"):
                d = root / name
                d.mkdir()
                summary = dict(
                    family=name,
                    dataset="toy",
                    split="split",
                    seed=1327,
                    strict_ood=True,
                    split_info=self.info,
                    ood=dict(n_groups=1),
                )
                (d / "run.json").write_text(json.dumps(summary))
                pg = d / "run_ood_per_group.csv"
                pg.write_text(
                    "comb,cell_type,drug,dose,regime,data_seed,split_sha256\nB_D,B,D,1,unseen_ct_seen_drug,1327,"
                    + self.info["split_sha256"]
                    + "\n"
                )
            self.assertEqual(len(list(records(root, 1327))), 2)
            self.assertEqual(len(list(records(root, 42))), 0)
            pg.write_text(pg.read_text().replace("B_D", "B_E"))
            with self.assertRaises(ValueError):
                list(records(root, 1327))
            pg.write_text(pg.read_text().splitlines()[0] + "\n")
            with self.assertRaises(ValueError):
                list(records(root, 1327))


if __name__ == "__main__":
    unittest.main()
