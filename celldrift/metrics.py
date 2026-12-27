"""GPU-accelerated perturbation evaluation and 5-protocol artifact-free biological DEG audit."""

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from geomloss import SamplesLoss
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

from celldrift.data import DatasetConfig


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = pearsonr(a, b)[0]
    return 0.0 if np.isnan(r) else float(r)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = spearmanr(a, b)[0]
    return 0.0 if np.isnan(r) else float(r)


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_pred = np.clip(y_pred, -3e12, 3e12)
    return float(r2_score(y_true, y_pred))


class PerturbationEvaluator:
    """
    Fast GPU evaluator reporting population-level, perturbation-delta, distribution-level
    (Sinkhorn & Energy distance), and single-cell heterogeneity metrics alongside per-cell-type
    and Q1-Q4 cell-type specificity breakdowns.
    """

    def __init__(
        self,
        adata,
        cfg: DatasetConfig,
        split_key: str = "split",
        device: str = "cuda",
        max_sinkhorn_cells: int = 512,
    ):
        self.cfg = cfg
        self.split_key = split_key
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_sinkhorn_cells = max_sinkhorn_cells
        self.sinkhorn_loss = SamplesLoss(loss="sinkhorn", blur=0.05, backend="tensorized").to(self.device)
        self.energy_loss = SamplesLoss(loss="energy", backend="tensorized").to(self.device)

        self.X_csr = adata.X.tocsr() if sp.issparse(adata.X) else adata.X
        self.FM_all = np.asarray(adata.obsm[cfg.fm_key], dtype=np.float32)
        self.var_names = adata.var_names
        self.de_genes = adata.uns[cfg.degs_key]
        self.obs = adata.obs

        sp_vals = self.obs[split_key].astype(str).values
        ctrl_vals = self.obs[cfg.control_key].values == 1
        tr_trt_mask = (sp_vals == "train") & (~ctrl_vals)
        self.seen_train_cts = set(np.unique(self.obs[cfg.celltype_key].astype(str).values[tr_trt_mask]).tolist())
        self.seen_train_drugs = set(np.unique(self.obs[cfg.perturbation_key].astype(str).values[tr_trt_mask]).tolist())

        self.train_drug_deltas = self._compute_train_drug_deltas()
        self.eval_groups = {
            "iid": self._prepare_split_groups("test"),
            "ood": self._prepare_split_groups("ood"),
        }

    def _compute_train_drug_deltas(self) -> Dict[str, np.ndarray]:
        cfg = self.cfg
        sp_vals = self.obs[self.split_key].values
        ctrl_vals = self.obs[cfg.control_key].values == 1
        ct_vals = self.obs[cfg.celltype_key].values
        comb_vals = self.obs[cfg.pert_category].values
        add_vals = self.obs[cfg.additive_key].values

        tr_ctrl_mean = {}
        for ct in np.unique(ct_vals[sp_vals == "train"]):
            pos = np.where((sp_vals == "train") & ctrl_vals & (ct_vals == ct))[0]
            if len(pos) > 0:
                tr_ctrl_mean[ct] = np.asarray(self.X_csr[pos].mean(axis=0)).flatten()

        pos_tr = np.where((sp_vals == "train") & (~ctrl_vals))[0]
        df_tr = pd.DataFrame({"comb": comb_vals[pos_tr], "pos": pos_tr})
        by_key: Dict[str, List[np.ndarray]] = {}
        for _, sub in df_tr.groupby("comb", observed=True):
            if len(sub) <= 5:
                continue
            p0 = sub["pos"].values[0]
            ct = ct_vals[p0]
            akey = str(add_vals[p0])
            if ct in tr_ctrl_mean:
                m = np.asarray(self.X_csr[sub["pos"].values].mean(axis=0)).flatten()
                by_key.setdefault(akey, []).append(m - tr_ctrl_mean[ct])
        return {k: np.mean(vs, axis=0) for k, vs in by_key.items()}

    def _prepare_split_groups(self, split_label: str) -> Dict:
        cfg = self.cfg
        sp_vals = self.obs[self.split_key].values
        ctrl_vals = self.obs[cfg.control_key].values == 1
        ct_vals = self.obs[cfg.celltype_key].values
        comb_vals = self.obs[cfg.pert_category].values
        drug_vals = self.obs[cfg.perturbation_key].values
        dose_vals = self.obs[cfg.dose_key].values
        add_vals = self.obs[cfg.additive_key].values

        ctrl_pools = {}
        ct_ctrl_stats = {}
        for ct in np.unique(ct_vals[sp_vals == split_label]):
            pos_c = np.where((sp_vals == split_label) & ctrl_vals & (ct_vals == ct))[0]
            if len(pos_c) < 5:
                continue
            X_c = self.X_csr[pos_c].toarray().astype(np.float32) if sp.issparse(self.X_csr) else np.asarray(self.X_csr[pos_c], dtype=np.float32)
            FM_c = self.FM_all[pos_c].copy()
            ctrl_pools[str(ct)] = {"X": X_c, "FM": FM_c, "mean": X_c.mean(axis=0)}

            # Full-cell-type control mean/var for exact Scanpy t-test Top-100 DEGs
            pos_c_all = np.where(ctrl_vals & (ct_vals == ct))[0]
            if len(pos_c_all) == len(pos_c):
                X_c_stat = X_c
            else:
                X_c_stat = self.X_csr[pos_c_all].toarray().astype(np.float32) if sp.issparse(self.X_csr) else np.asarray(self.X_csr[pos_c_all], dtype=np.float32)
            nc = max(len(X_c_stat), 2)
            mc = X_c_stat.mean(axis=0, dtype=np.float64)
            vc = X_c_stat.var(axis=0, ddof=1, dtype=np.float64)
            ct_ctrl_stats[str(ct)] = (mc, vc / nc)

        pos_t = np.where((sp_vals == split_label) & (~ctrl_vals))[0]
        df_t = pd.DataFrame({"comb": comb_vals[pos_t], "pos": pos_t})
        # Map comb -> all treated cell indices in dataset (matches official rank_genes_groups_by_cov)
        all_trt_pos = np.where(~ctrl_vals)[0]
        comb_to_all_pos = (
            pd.DataFrame({"comb": comb_vals[all_trt_pos].astype(str), "pos": all_trt_pos})
            .groupby("comb", observed=True)["pos"]
            .apply(np.asarray)
            .to_dict()
        )
        groups = []
        n_genes_total = int(len(self.var_names))
        top100_k = min(100, n_genes_total)
        for comb, sub in df_t.groupby("comb", observed=True):
            if len(sub) <= 5:
                continue
            if "dmso" in str(comb).lower() or "control" in str(comb).lower():
                continue
            if comb not in self.de_genes:
                continue
            idx_de = np.where(self.var_names.isin(np.array(self.de_genes[comb])))[0]
            if len(idx_de) < 2:
                continue
            pos_arr = sub["pos"].values
            ct = str(ct_vals[pos_arr[0]])
            if ct not in ctrl_pools:
                continue
            X_t = self.X_csr[pos_arr].toarray().astype(np.float32) if sp.issparse(self.X_csr) else np.asarray(self.X_csr[pos_arr], dtype=np.float32)
            # Welch t-test top-100 DEGs over full comb group (exact superset of official Scanpy t-test top-50)
            full_pos = comb_to_all_pos.get(str(comb), pos_arr)
            if len(full_pos) == len(pos_arr):
                X_t_stat = X_t
            else:
                X_t_stat = self.X_csr[full_pos].toarray().astype(np.float32) if sp.issparse(self.X_csr) else np.asarray(self.X_csr[full_pos], dtype=np.float32)
            mc, vc_over_nc = ct_ctrl_stats[ct]
            nt = max(len(X_t_stat), 2)
            mt = X_t_stat.mean(axis=0, dtype=np.float64)
            vt = X_t_stat.var(axis=0, ddof=1, dtype=np.float64)
            denom = np.sqrt(vt / nt + vc_over_nc)
            tstat = np.divide(mt - mc, denom, out=np.zeros_like(mt), where=denom > 0)
            ranked100 = np.argsort(-np.abs(tstat))[:top100_k]
            if len(idx_de) < top100_k:
                in_de = np.zeros(n_genes_total, dtype=bool)
                in_de[idx_de] = True
                extra = [int(g_i) for g_i in ranked100 if not in_de[g_i]]
                idx_de100 = np.concatenate([idx_de, np.array(extra[: top100_k - len(idx_de)], dtype=np.int64)])
            else:
                idx_de100 = idx_de[:top100_k]
            groups.append({
                "comb": str(comb),
                "cell_type": ct,
                "drug": str(drug_vals[pos_arr[0]]),
                "dose": float(dose_vals[pos_arr[0]]),
                "additive_key": str(add_vals[pos_arr[0]]),
                "idx_de": idx_de,
                "idx_de100": idx_de100,
                "X_true": X_t,
                "y_true_mean": X_t.mean(axis=0),
            })
        return {"ctrl_pools": ctrl_pools, "groups": groups}

    @torch.no_grad()
    def evaluate(
        self,
        predict_fn: Callable[[np.ndarray, np.ndarray, str, float, str], np.ndarray],
        splits: Tuple[str, ...] = ("iid", "ood"),
        compute_sinkhorn: bool = True,
    ) -> Tuple[Dict, Dict[str, pd.DataFrame]]:
        """
        Evaluate predict_fn(X_ctrl_np, FM_ctrl_np, drug_name, dose, cell_type) -> np.ndarray [N_ctrl, G].
        """
        t0 = time.time()
        summary: Dict = {}
        per_group_dfs: Dict[str, pd.DataFrame] = {}

        for sp_name in splits:
            data = self.eval_groups[sp_name]
            ctrl_pools = data["ctrl_pools"]
            groups = data["groups"]
            rows = []

            for g in groups:
                ct = g["cell_type"]
                cp = ctrl_pools[ct]
                idx_de = g["idx_de"]
                idx_de100 = g["idx_de100"]
                yt_m = g["y_true_mean"]
                ctrl_m = cp["mean"]
                X_true = g["X_true"]

                preds = predict_fn(cp["X"], cp["FM"], g["drug"], g["dose"], ct)
                if isinstance(preds, torch.Tensor):
                    preds = preds.detach().cpu().numpy()
                preds = np.asarray(preds, dtype=np.float32)
                yp_m = preds.mean(axis=0)

                true_d = yt_m - ctrl_m
                pred_d = yp_m - ctrl_m
                true_d_de = true_d[idx_de]
                pred_d_de = pred_d[idx_de]
                true_d_de100 = true_d[idx_de100]
                pred_d_de100 = pred_d[idx_de100]

                r2_all_raw = safe_r2(yt_m, yp_m)
                r2_de_raw = safe_r2(yt_m[idx_de], yp_m[idx_de])
                r2_de100_raw = safe_r2(yt_m[idx_de100], yp_m[idx_de100])
                r2_delta_de = safe_r2(true_d_de, pred_d_de)

                shrink_de = float(np.linalg.norm(pred_d_de)) / (float(np.linalg.norm(true_d_de)) + 1e-8)
                sign_acc_de = float(np.mean(np.sign(true_d_de) == np.sign(pred_d_de)))
                sign_acc_de100 = float(np.mean(np.sign(true_d_de100) == np.sign(pred_d_de100)))
                top20 = idx_de[np.argsort(np.abs(true_d_de))[-min(20, len(idx_de)):]]
                sign_acc_top20 = float(np.mean(np.sign(true_d[top20]) == np.sign(pred_d[top20])))

                std_t = X_true.std(axis=0)
                std_p = preds.std(axis=0)
                mask_all = std_t > 1e-2
                var_ratio_all = float(np.median(std_p[mask_all] / std_t[mask_all])) if mask_all.any() else 0.0
                mask_de = std_t[idx_de] > 1e-2
                var_ratio_de = float(np.median(std_p[idx_de][mask_de] / std_t[idx_de][mask_de])) if mask_de.any() else 0.0

                sinkhorn_de, energy_de = 0.0, 0.0
                if compute_sinkhorn:
                    yt_de_sc = X_true[:self.max_sinkhorn_cells, idx_de]
                    yp_de_sc = preds[:self.max_sinkhorn_cells, idx_de]
                    if float(yp_de_sc.max() - yp_de_sc.min()) > 1e-4 or float(yt_de_sc.max() - yt_de_sc.min()) > 1e-4:
                        t_true = torch.from_numpy(yt_de_sc).to(self.device)
                        t_pred = torch.from_numpy(yp_de_sc).to(self.device)
                        sinkhorn_de = float(self.sinkhorn_loss(t_true, t_pred).item())
                        energy_de = float(self.energy_loss(t_true, t_pred).item())

                tr_d = self.train_drug_deltas.get(g["additive_key"], None)
                tr_sim_de = safe_pearson(true_d_de, tr_d[idx_de]) if tr_d is not None else np.nan

                ct_tag = "seen_ct" if ct in self.seen_train_cts else "unseen_ct"
                drug_tag = "seen_drug" if g["drug"] in self.seen_train_drugs else "unseen_drug"
                regime = f"{ct_tag}_{drug_tag}"

                rows.append({
                    "comb": g["comb"],
                    "cell_type": ct,
                    "drug": g["drug"],
                    "regime": regime,
                    "r2score": max(r2_all_raw, 0.0),
                    "r2score_de": max(r2_de_raw, 0.0),
                    "r2score_de_raw": r2_de_raw,
                    "r2score_de100": max(r2_de100_raw, 0.0),
                    "r2score_de100_raw": r2_de100_raw,
                    "r2_delta_de": r2_delta_de,
                    "pearson": safe_pearson(yt_m, yp_m),
                    "pearson_de": safe_pearson(yt_m[idx_de], yp_m[idx_de]),
                    "pearson_de100": safe_pearson(yt_m[idx_de100], yp_m[idx_de100]),
                    "mse": float(np.mean((yt_m - yp_m) ** 2)),
                    "mse_de": float(np.mean((yt_m[idx_de] - yp_m[idx_de]) ** 2)),
                    "mse_de100": float(np.mean((yt_m[idx_de100] - yp_m[idx_de100]) ** 2)),
                    "pearson_delta": safe_pearson(true_d, pred_d),
                    "pearson_delta_de": safe_pearson(true_d_de, pred_d_de),
                    "pearson_delta_de100": safe_pearson(true_d_de100, pred_d_de100),
                    "spearman_delta": safe_spearman(true_d, pred_d),
                    "spearman_delta_de": safe_spearman(true_d_de, pred_d_de),
                    "spearman_delta_de100": safe_spearman(true_d_de100, pred_d_de100),
                    "sign_acc_de": sign_acc_de,
                    "sign_acc_de100": sign_acc_de100,
                    "sign_acc_top20": sign_acc_top20,
                    "shrink_de": shrink_de,
                    "var_ratio_all": var_ratio_all,
                    "var_ratio_de": var_ratio_de,
                    "sinkhorn_de": sinkhorn_de,
                    "energy_de": energy_de,
                    "tr_sim_de": tr_sim_de,
                })

            df = pd.DataFrame(rows)
            per_group_dfs[sp_name] = df
            summary[sp_name] = {
                "n_groups": len(df),
                "r2score": float(df["r2score"].mean()),
                "r2score_de": float(df["r2score_de"].mean()),
                "r2score_de_raw": float(df["r2score_de_raw"].mean()),
                "r2score_de100": float(df["r2score_de100"].mean()),
                "r2score_de100_raw": float(df["r2score_de100_raw"].mean()),
                "r2_delta_de_med": float(df["r2_delta_de"].median()),
                "pearson": float(df["pearson"].mean()),
                "pearson_de": float(df["pearson_de"].mean()),
                "pearson_de100": float(df["pearson_de100"].mean()),
                "mse": float(df["mse"].mean()),
                "mse_de": float(df["mse_de"].mean()),
                "mse_de100": float(df["mse_de100"].mean()),
                "pearson_delta": float(df["pearson_delta"].mean()),
                "pearson_delta_de": float(df["pearson_delta_de"].mean()),
                "pearson_delta_de100": float(df["pearson_delta_de100"].mean()),
                "spearman_delta": float(df["spearman_delta"].mean()),
                "spearman_delta_de": float(df["spearman_delta_de"].mean()),
                "spearman_delta_de100": float(df["spearman_delta_de100"].mean()),
                "sign_acc_de": float(df["sign_acc_de"].mean()),
                "sign_acc_de100": float(df["sign_acc_de100"].mean()),
                "sign_acc_top20": float(df["sign_acc_top20"].mean()),
                "shrink_de_med": float(df["shrink_de"].median()),
                "var_ratio_all_med": float(df["var_ratio_all"].median()),
                "var_ratio_de_med": float(df["var_ratio_de"].median()),
                "sinkhorn_de": float(df["sinkhorn_de"].mean()),
                "energy_de": float(df["energy_de"].mean()),
            }

            by_ct = {}
            for ct, sub in df.groupby("cell_type"):
                by_ct[str(ct)] = {
                    "n": len(sub),
                    "r2score_de": float(sub["r2score_de"].mean()),
                    "r2score_de100": float(sub["r2score_de100"].mean()),
                    "pearson_de": float(sub["pearson_de"].mean()),
                    "pearson_de100": float(sub["pearson_de100"].mean()),
                    "mse_de": float(sub["mse_de"].mean()),
                    "pearson_delta": float(sub["pearson_delta"].mean()),
                    "pearson_delta_de": float(sub["pearson_delta_de"].mean()),
                    "pearson_delta_de100": float(sub["pearson_delta_de100"].mean()),
                    "spearman_delta_de": float(sub["spearman_delta_de"].mean()),
                    "spearman_delta_de100": float(sub["spearman_delta_de100"].mean()),
                    "sign_acc_de": float(sub["sign_acc_de"].mean()),
                    "shrink_de_med": float(sub["shrink_de"].median()),
                    "var_ratio_all_med": float(sub["var_ratio_all"].median()),
                    "sinkhorn_de": float(sub["sinkhorn_de"].mean()),
                }
            summary["%s_by_ct" % sp_name] = by_ct

            if sp_name == "ood":
                if df["regime"].nunique() > 1:
                    by_reg = {}
                    for reg, sub in df.groupby("regime"):
                        by_reg[str(reg)] = {
                            "n": len(sub),
                            "r2score": float(sub["r2score"].mean()),
                            "r2score_de": float(sub["r2score_de"].mean()),
                            "r2score_de_raw": float(sub["r2score_de_raw"].mean()),
                            "r2score_de100": float(sub["r2score_de100"].mean()),
                            "pearson_de": float(sub["pearson_de"].mean()),
                            "pearson_de100": float(sub["pearson_de100"].mean()),
                            "mse_de": float(sub["mse_de"].mean()),
                            "pearson_delta_de": float(sub["pearson_delta_de"].mean()),
                            "pearson_delta_de100": float(sub["pearson_delta_de100"].mean()),
                            "spearman_delta_de": float(sub["spearman_delta_de"].mean()),
                            "spearman_delta_de100": float(sub["spearman_delta_de100"].mean()),
                            "sign_acc_de": float(sub["sign_acc_de"].mean()),
                            "sign_acc_top20": float(sub["sign_acc_top20"].mean()),
                            "shrink_de_med": float(sub["shrink_de"].median()),
                            "var_ratio_all_med": float(sub["var_ratio_all"].median()),
                            "sinkhorn_de": float(sub["sinkhorn_de"].mean()),
                            "energy_de": float(sub["energy_de"].mean()),
                        }
                    summary["ood_by_regime"] = by_reg

                valid = df.dropna(subset=["tr_sim_de"]).copy()
                if len(valid) >= 8:
                    valid["q"] = pd.qcut(valid["tr_sim_de"], q=4, labels=["Q1_Specific", "Q2", "Q3", "Q4_Conserved"])
                    by_q = {}
                    for q, sub in valid.groupby("q", observed=False):
                        by_q[str(q)] = {
                            "n": len(sub),
                            "mse_de": float(sub["mse_de"].mean()),
                            "pearson_delta_de": float(sub["pearson_delta_de"].mean()),
                            "spearman_delta_de": float(sub["spearman_delta_de"].mean()),
                            "sign_acc_de": float(sub["sign_acc_de"].mean()),
                            "sinkhorn_de": float(sub["sinkhorn_de"].mean()),
                        }
                    summary["ood_by_specificity"] = by_q

        summary["eval_elapsed_sec"] = round(time.time() - t0, 2)
        return summary, per_group_dfs


CLEAN_DEG_PROTOCOLS = ("official_50", "official_expr", "upreg_25", "balanced_50", "expressed_50")


def build_deg_protocol_indices(mu_c: np.ndarray, mu_t: np.ndarray, idx_official: np.ndarray) -> Dict[str, np.ndarray]:
    """Construct the 5 complementary DEG evaluation gene sets for one perturbation group."""
    delta = mu_t - mu_c
    p_off = idx_official
    p_off_expr = idx_official[mu_t[idx_official] >= 0.01]

    up_cand = np.where(delta > 1e-4)[0]
    dn_cand = np.where(delta < -1e-4)[0]
    up_idx = up_cand[np.argsort(-delta[up_cand])[:25]] if len(up_cand) > 0 else np.array([], dtype=np.int64)
    dn_idx = dn_cand[np.argsort(delta[dn_cand])[:25]] if len(dn_cand) > 0 else np.array([], dtype=np.int64)
    p_bal = np.concatenate([up_idx, dn_idx])

    expr_cand = np.where((mu_t >= 0.02) & (mu_c >= 0.02))[0]
    p_expr = expr_cand[np.argsort(-np.abs(delta[expr_cand]))[:50]] if len(expr_cand) >= 5 else np.array([], dtype=np.int64)

    return {
        "official_50": p_off,
        "official_expr": p_off_expr,
        "upreg_25": up_idx,
        "balanced_50": p_bal,
        "expressed_50": p_expr,
    }


class CleanDEGAuditor:
    """
    GPU-cached 5-protocol biological DEG auditor that exposes zero-dropout benchmark artifacts
    and evaluates genuine bidirectional transcriptional response:
      1. official_50   : Original Wilcoxon top-50 DEGs from AnnData.uns.
      2. official_expr : Same official top-50 DEGs restricted to expressed genes (mu_treat >= 0.01).
      3. upreg_25      : Top-25 upregulated genes (mu_treat > mu_ctrl); immune to negative-bias cheating.
      4. balanced_50   : Top-25 upregulated + Top-25 downregulated genes by |delta|.
      5. expressed_50  : Top-50 genes by |delta| among expressed genes (mu_treat >= 0.02 & mu_ctrl >= 0.02).
    """

    def __init__(self, evaluator: PerturbationEvaluator, max_sinkhorn_cells: int = 512, seed: int = 1327):
        self.device = evaluator.device
        self.cfg = evaluator.cfg
        self.seen_train_cts = evaluator.seen_train_cts
        self.seen_train_drugs = evaluator.seen_train_drugs
        self.train_drug_deltas = {k: torch.from_numpy(v).to(self.device) for k, v in evaluator.train_drug_deltas.items()}
        self.sinkhorn_fn = SamplesLoss(loss="sinkhorn", p=2, blur=0.05, backend="tensorized")

        sp_data = evaluator.eval_groups["ood"]
        rng = np.random.default_rng(seed)

        self.ctrl_gpu = {}
        for ct, cp in sp_data["ctrl_pools"].items():
            N = len(cp["X"])
            sub_idx = rng.choice(N, size=min(N, max_sinkhorn_cells), replace=False) if N > max_sinkhorn_cells else np.arange(N)
            self.ctrl_gpu[ct] = {
                "X_full": torch.from_numpy(cp["X"]).to(self.device),
                "FM_full": torch.from_numpy(cp["FM"]).to(self.device),
                "mu_c_t": torch.from_numpy(cp["mean"]).to(self.device),
                "mu_c": cp["mean"],
                "sub_idx": torch.from_numpy(sub_idx).long().to(self.device),
            }

        self.group_meta = []
        for g in sp_data["groups"]:
            ct = g["cell_type"]
            X_t = g["X_true"]
            mu_t = g["y_true_mean"]
            mu_c = self.ctrl_gpu[ct]["mu_c"]
            std_t = X_t.std(axis=0)
            active = std_t > 0.05
            Xt_sub = X_t[rng.choice(len(X_t), size=max_sinkhorn_cells, replace=False)] if len(X_t) > max_sinkhorn_cells else X_t
            p_idxs = build_deg_protocol_indices(mu_c, mu_t, g["idx_de"])
            p_idxs_t = {k: torch.from_numpy(v).long().to(self.device) for k, v in p_idxs.items()}
            self.group_meta.append({
                "g": g,
                "ct": ct,
                "mu_t": mu_t,
                "mu_c": mu_c,
                "std_t": std_t,
                "active": active,
                "Xt_sub_t": torch.from_numpy(Xt_sub).to(self.device),
                "p_idxs": p_idxs,
                "p_idxs_t": p_idxs_t,
            })

    @torch.no_grad()
    def _sinkhorn_gpu(self, Yp_sub_t: torch.Tensor, Xt_sub_t: torch.Tensor, idx_t: torch.Tensor) -> float:
        a = Yp_sub_t[:, idx_t]
        b = Xt_sub_t[:, idx_t]
        lo = min(float(a.min().item()), float(b.min().item()))
        hi = max(float(a.max().item()), float(b.max().item()))
        if hi - lo < 1e-4:
            return 0.0
        return float(self.sinkhorn_fn(a, b).item())

    @torch.no_grad()
    def audit_predictor(
        self,
        pred_gpu_fn: Callable[[Dict[str, torch.Tensor], str, float, str], Tuple[np.ndarray, np.ndarray, torch.Tensor]],
    ) -> Dict:
        records: Dict[str, List[Dict]] = {p: [] for p in CLEAN_DEG_PROTOCOLS}
        sc_vars = []

        for meta in self.group_meta:
            g = meta["g"]
            ct = meta["ct"]
            pool = self.ctrl_gpu[ct]
            mu_p, std_p, Yp_sub_t = pred_gpu_fn(pool, g["drug"], g["dose"], ct)

            active = meta["active"]
            vr = float(np.median(std_p[active] / (meta["std_t"][active] + 1e-8))) if active.sum() > 0 else 0.0
            sc_vars.append(vr)

            mu_c, mu_t = meta["mu_c"], meta["mu_t"]
            true_d_all = mu_t - mu_c
            pred_d_all = mu_p - mu_c

            for p_name in CLEAN_DEG_PROTOCOLS:
                idx = meta["p_idxs"][p_name]
                if len(idx) < 5:
                    continue
                td = true_d_all[idx]
                pd_vec = pred_d_all[idx]
                ct_tag = "seen_ct" if ct in self.seen_train_cts else "unseen_ct"
                drug_tag = "seen_drug" if g["drug"] in self.seen_train_drugs else "unseen_drug"
                records[p_name].append({
                    "ct": ct,
                    "regime": f"{ct_tag}_{drug_tag}",
                    "r2_de": max(safe_r2(mu_t[idx], mu_p[idx]), 0.0),
                    "p_de": safe_pearson(mu_t[idx], mu_p[idx]),
                    "mse_de": float(np.mean((mu_t[idx] - mu_p[idx]) ** 2)),
                    "p_d_de": safe_pearson(pd_vec, td),
                    "sp_d_de": safe_spearman(pd_vec, td),
                    "sign_acc": float(np.mean(np.sign(pd_vec) == np.sign(td))),
                    "shrink": float(np.linalg.norm(pd_vec) / (np.linalg.norm(td) + 1e-8)),
                    "sinkhorn": self._sinkhorn_gpu(Yp_sub_t, meta["Xt_sub_t"], meta["p_idxs_t"][p_name]),
                    "n_genes": len(idx),
                })

        out: Dict = {"sc_var_med": float(np.median(sc_vars)), "protocols": {}}
        for p_name, recs in records.items():
            if not recs:
                out["protocols"][p_name] = None
                continue
            by_ct = {}
            for ct in sorted(set(r["ct"] for r in recs)):
                sub = [r for r in recs if r["ct"] == ct]
                by_ct[ct] = {
                    "n": len(sub),
                    "avg_genes": float(np.mean([r["n_genes"] for r in sub])),
                    "r2_de": float(np.mean([r["r2_de"] for r in sub])),
                    "p_de": float(np.mean([r["p_de"] for r in sub])),
                    "mse_de": float(np.mean([r["mse_de"] for r in sub])),
                    "p_d_de": float(np.mean([r["p_d_de"] for r in sub])),
                    "sp_d_de": float(np.mean([r["sp_d_de"] for r in sub])),
                    "sign_acc": float(np.mean([r["sign_acc"] for r in sub])),
                    "shrink_med": float(np.median([r["shrink"] for r in sub])),
                    "sinkhorn": float(np.mean([r["sinkhorn"] for r in sub])),
                }
            by_regime = {}
            reg_set = sorted(set(r["regime"] for r in recs))
            if len(reg_set) > 1:
                for reg in reg_set:
                    sub = [r for r in recs if r["regime"] == reg]
                    by_regime[reg] = {
                        "n": len(sub),
                        "avg_genes": float(np.mean([r["n_genes"] for r in sub])),
                        "r2_de": float(np.mean([r["r2_de"] for r in sub])),
                        "p_de": float(np.mean([r["p_de"] for r in sub])),
                        "mse_de": float(np.mean([r["mse_de"] for r in sub])),
                        "p_d_de": float(np.mean([r["p_d_de"] for r in sub])),
                        "sp_d_de": float(np.mean([r["sp_d_de"] for r in sub])),
                        "sign_acc": float(np.mean([r["sign_acc"] for r in sub])),
                        "shrink_med": float(np.median([r["shrink"] for r in sub])),
                        "sinkhorn": float(np.mean([r["sinkhorn"] for r in sub])),
                    }
            proto_entry = {
                "n_groups": len(recs),
                "avg_genes": float(np.mean([r["n_genes"] for r in recs])),
                "r2_de": float(np.mean([r["r2_de"] for r in recs])),
                "p_de": float(np.mean([r["p_de"] for r in recs])),
                "mse_de": float(np.mean([r["mse_de"] for r in recs])),
                "p_d_de": float(np.mean([r["p_d_de"] for r in recs])),
                "sp_d_de": float(np.mean([r["sp_d_de"] for r in recs])),
                "sign_acc": float(np.mean([r["sign_acc"] for r in recs])),
                "shrink_med": float(np.median([r["shrink"] for r in recs])),
                "sinkhorn": float(np.mean([r["sinkhorn"] for r in recs])),
                "by_ct": by_ct,
            }
            if by_regime:
                proto_entry["by_regime"] = by_regime
            out["protocols"][p_name] = proto_entry
        return out

    def audit_baselines(self) -> Dict[str, Dict]:
        """Audit built-in sanity baselines: Drug-Blind (0.5x Ctrl), No-Change Ctrl, and Naive Additive."""
        add_key = self.cfg.additive_key
        tr_deltas = self.train_drug_deltas

        @torch.no_grad()
        def _blind(pool, drug, dose, ct):
            Y = 0.5 * pool["X_full"]
            Yp_sub = Y[pool["sub_idx"]]
            return Y.mean(0).cpu().numpy(), Yp_sub.std(0, unbiased=False).cpu().numpy(), Yp_sub

        @torch.no_grad()
        def _ctrl(pool, drug, dose, ct):
            Y = pool["X_full"]
            Yp_sub = Y[pool["sub_idx"]]
            return pool["mu_c"], Yp_sub.std(0, unbiased=False).cpu().numpy(), Yp_sub

        @torch.no_grad()
        def _add(pool, drug, dose, ct):
            k = ("%s_%s" % (drug, dose)) if add_key == "drug_dose_name" else drug
            d = tr_deltas.get(k, None)
            Y = pool["X_full"] if d is None else F.relu(pool["X_full"] + d.unsqueeze(0))
            Yp_sub = Y[pool["sub_idx"]]
            return Y.mean(0).cpu().numpy(), Yp_sub.std(0, unbiased=False).cpu().numpy(), Yp_sub

        return {
            "drug_blind_0.5x": self.audit_predictor(_blind),
            "no_change_ctrl": self.audit_predictor(_ctrl),
            "naive_additive": self.audit_predictor(_add),
        }

    def audit_model(self, model, d2i: Dict[str, int], use_flow: bool = True, steps: int = 4) -> Dict:
        """Audit a CellDriftModel instance across all 5 biological DEG protocols."""
        model.eval()

        @torch.no_grad()
        def _pred(pool, drug, dose, ct):
            Y = model.predict_pool_tensor(
                pool["X_full"],
                pool["FM_full"],
                drug_id=d2i[drug],
                dose=dose,
                use_flow=use_flow,
                steps=steps,
                batch_size=1024,
            )
            Yp_sub = Y[pool["sub_idx"]]
            return Y.mean(0).cpu().numpy(), Yp_sub.std(0, unbiased=False).cpu().numpy(), Yp_sub

        return self.audit_predictor(_pred)
