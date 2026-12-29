"""Core CellDrift architecture: Manifold-Gated FiLM + Unbiased Mean Backbone + Decoupled Subspace Flow."""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from celldrift.transport import exact_mean_transport


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for continuous flow time t in [0, 1]."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1))
        args = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class CellDriftModel(nn.Module):
    """
    CellDrift: Decoupled Mean-Subspace Transport Flow with Manifold Distance Gating.

    Architecture components:
      1. Drug & Dose Encoder: Standardized molecular descriptors (RDKit) + dropped drug ID
         embedding, modulated by a Softplus dose-response gate.
      2. Manifold-Gated FiLM Interaction: L2-normalized single-cell foundation embeddings (e.g. scGPT)
         modulate drug representations via FiLM, attenuated at inference by unsupervised cosine
         distance to training cell-type centroids:
             alpha(e0) = exp(-ood_tau * (1 - max_k <e0_norm, c_k>)).
      3. Unbiased Population Shift Backbone:
             delta = delta_shared(d) + alpha(e0) * delta_spec(h_int)
         Supervised directly against (mu_treat - mu_ctrl) to prevent Jensen inflation and
         ReLU dead-zone drift.
      4. Exact-Mean Single-Cell Anchor:
             x_anchor = exact_mean_transport(x0, mu0, ReLU(mu0 + mean(delta))).
      5. Decoupled r-dim PCA Subspace Conditional Flow Matching:
         Operates exclusively in a strict train-only PCA co-expression subspace U with stop-grad
         on (x_anchor, h_int), yielding disjoint parameter sets and zero loss-weight tuning.
    """

    def __init__(
        self,
        num_genes: int,
        num_drugs: int,
        drug_emb_matrix: torch.Tensor,
        train_centroids: torch.Tensor,
        pca_basis: torch.Tensor,
        fm_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        context_noise_std: float = 0.10,
        ood_tau: float = 25.0,
        drug_ood_tau: float = 3.0,
        ode_steps: int = 4,
        train_drug_ids: Optional[Sequence[int]] = None,
        drug_fp_matrix: Optional[torch.Tensor] = None,
        drug_id_dropout: float = 0.50,
        fp_dropout: float = 0.20,
        stage1_struct_only: bool = True,
    ):
        super().__init__()
        self.num_genes = int(num_genes)
        self.num_drugs = int(num_drugs)
        self.fm_dim = int(fm_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.context_noise_std = float(context_noise_std)
        self.ood_tau = float(ood_tau)
        self.drug_ood_tau = float(drug_ood_tau)
        self.ode_steps = int(ode_steps)
        self.subspace_dim = int(pca_basis.shape[1])
        self.drug_id_dropout = float(drug_id_dropout)
        self.fp_dropout = float(fp_dropout)
        self.stage1_struct_only = bool(stage1_struct_only)
        self.use_fingerprints = drug_fp_matrix is not None

        self.register_buffer("train_centroids", F.normalize(train_centroids.float(), p=2, dim=-1))
        self.register_buffer("pca_basis", pca_basis.float())  # [G, r]

        # Strict train-only RDKit 2D standardization (zero unseen-drug leakage)
        raw_rdkit = torch.nan_to_num(drug_emb_matrix.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if train_drug_ids is not None and len(train_drug_ids) > 0:
            tr_ids = sorted(set(int(i) for i in train_drug_ids))
            tr_idx = torch.tensor(tr_ids, dtype=torch.long)
            ref_rdkit = raw_rdkit[tr_idx]
            seen_mask = torch.zeros(num_drugs, dtype=torch.bool)
            seen_mask[tr_idx] = True
        else:
            tr_idx = torch.arange(num_drugs, dtype=torch.long)
            ref_rdkit = raw_rdkit
            seen_mask = torch.ones(num_drugs, dtype=torch.bool)

        r_mean = ref_rdkit.mean(dim=0, keepdim=True)
        r_std = ref_rdkit.std(dim=0, keepdim=True).clamp(min=1e-5)
        rdkit_z = ((raw_rdkit - r_mean) / r_std).clamp(-5.0, 5.0)
        self.register_buffer("rdkit_table", rdkit_z)
        self.register_buffer("seen_drug_mask", seen_mask)
        rdkit_dim = int(drug_emb_matrix.shape[1])

        # ---- Branch A: Unbiased Population Mean-Shift Backbone (trained strictly by L_mean) ----
        self.drug_id_emb = nn.Embedding(num_drugs, hidden_dim)
        nn.init.normal_(self.drug_id_emb.weight, std=0.02)

        self.rdkit_encoder = nn.Sequential(
            nn.Linear(rdkit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        if self.use_fingerprints:
            fp_raw = torch.nan_to_num(drug_fp_matrix.float(), nan=0.0, posinf=0.0, neginf=0.0)
            self.fp_dim = int(fp_raw.shape[1])
            self.register_buffer("fp_table", fp_raw)
            fp_tr = fp_raw[tr_idx]

            # 1) Exact pairwise Tanimoto + RDKit-cosine chemical similarity to seen training drugs
            inter = fp_raw @ fp_tr.T
            s_all = fp_raw.sum(dim=1, keepdim=True)
            s_tr = fp_tr.sum(dim=1, keepdim=True).T
            union = (s_all + s_tr - inter).clamp(min=1e-6)
            tanimoto = (inter / union).clamp(0.0, 1.0)
            rz_n = F.normalize(rdkit_z, p=2, dim=-1)
            cos_r = (rz_n @ rz_n[tr_idx].T).clamp(0.0, 1.0)
            chem_sim = 0.6 * tanimoto + 0.4 * cos_r
            self.register_buffer("tanimoto_to_train", tanimoto)
            self.register_buffer("chem_sim_to_train", chem_sim)
            self.num_train_drugs = int(tr_idx.numel())

            # 2) Train-only low-rank SVD of [ECFP4, FCFP4] (prevents 2048->512 overfitting on ~80-270 drugs)
            fp_tr_mean = fp_tr.mean(dim=0, keepdim=True)
            fp_tr_c = fp_tr - fp_tr_mean
            chem_rank = max(1, min(64, int(fp_tr_c.shape[0]) - 1, int(fp_tr_c.shape[1])))
            _, _, Vt_c = torch.linalg.svd(fp_tr_c, full_matrices=False)
            V_chem = Vt_c[:chem_rank].T.contiguous()  # [fp_dim, chem_rank]
            fp_z = (fp_raw - fp_tr_mean) @ V_chem
            fp_z_std = fp_z[tr_idx].std(dim=0, keepdim=True).clamp(min=1e-4)
            fp_z = (fp_z / fp_z_std).clamp(-5.0, 5.0)
            self.chem_rank = int(chem_rank)
            self.register_buffer("fp_svd_table", fp_z)

            self.fp_encoder = nn.Sequential(
                nn.Linear(self.chem_rank, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(min(dropout + 0.10, 0.45)),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.struct_fuse = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(min(dropout + 0.10, 0.45)),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            # Leave-one-out dual-kernel (Tanimoto + RDKit cosine) chemical analog attention
            self.train_drug_proto = nn.Parameter(torch.zeros(self.num_train_drugs, hidden_dim))
            self.tanimoto_log_temp = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
            self.sim_gate_scale = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
            self.sim_gate_bias = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))
            self.struct_out_norm = nn.LayerNorm(hidden_dim)

            # Cell-state general perturbation susceptibility head (stays active for seen cells under unseen drugs!)
            self.cell_base_head = nn.Sequential(
                nn.Linear(hidden_dim + 1, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_genes),
            )
            nn.init.zeros_(self.cell_base_head[-1].weight)
            nn.init.zeros_(self.cell_base_head[-1].bias)
        else:
            self.fp_dim = 0
            self.chem_rank = 0
            self.num_train_drugs = int(tr_idx.numel())

        self.doser = nn.Sequential(
            nn.Linear(hidden_dim + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Softplus(),
        )
        self.fm_encoder = nn.Sequential(
            nn.Linear(fm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.cell_to_film = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.shared_head = nn.Sequential(
            nn.Linear(hidden_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(384, num_genes),
        )
        nn.init.zeros_(self.shared_head[-1].weight)
        nn.init.zeros_(self.shared_head[-1].bias)

        self.spec_head = nn.Sequential(
            nn.Linear(hidden_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, num_genes),
        )
        nn.init.zeros_(self.spec_head[-1].weight)
        nn.init.zeros_(self.spec_head[-1].bias)

        # ---- Branch B: Decoupled r-dim PCA Subspace Velocity Field (trained strictly by L_sub-flow) ----
        self.time_emb = SinusoidalTimeEmbedding(64)
        self.subspace_vel = nn.Sequential(
            nn.Linear(self.subspace_dim + hidden_dim + 64, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, self.subspace_dim),
        )
        nn.init.zeros_(self.subspace_vel[-1].weight)
        nn.init.zeros_(self.subspace_vel[-1].bias)

    def get_config(self) -> Dict:
        return {
            "num_genes": self.num_genes,
            "num_drugs": self.num_drugs,
            "fm_dim": self.fm_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "context_noise_std": self.context_noise_std,
            "ood_tau": self.ood_tau,
            "drug_ood_tau": self.drug_ood_tau,
            "ode_steps": self.ode_steps,
            "subspace_dim": self.subspace_dim,
            "rdkit_dim": int(self.rdkit_table.shape[1]),
            "num_centroids": int(self.train_centroids.shape[0]),
            "use_fingerprints": self.use_fingerprints,
            "fp_dim": self.fp_dim,
            "chem_rank": self.chem_rank,
            "num_train_drugs": self.num_train_drugs,
            "drug_id_dropout": self.drug_id_dropout,
            "fp_dropout": self.fp_dropout,
            "stage1_struct_only": self.stage1_struct_only,
        }

    def save_checkpoint(self, path: str, extra: Optional[Dict] = None) -> None:
        payload = {
            "config": self.get_config(),
            "state_dict": self.state_dict(),
        }
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str, map_location: str = "cpu") -> Tuple["CellDriftModel", Dict]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        sd = payload["state_dict"]
        use_fp = bool(cfg.get("use_fingerprints", "fp_table" in sd))
        fp_mat = sd["fp_table"] if use_fp else None
        if "seen_drug_mask" in sd:
            tr_ids = torch.nonzero(sd["seen_drug_mask"], as_tuple=False).flatten().tolist()
        elif "tanimoto_to_train" in sd:
            tr_ids = list(range(int(sd["tanimoto_to_train"].shape[1])))
        else:
            tr_ids = None
        model = cls(
            num_genes=cfg["num_genes"],
            num_drugs=cfg["num_drugs"],
            drug_emb_matrix=torch.zeros(cfg["num_drugs"], cfg["rdkit_dim"]),
            train_centroids=sd["train_centroids"],
            pca_basis=sd["pca_basis"],
            fm_dim=cfg["fm_dim"],
            hidden_dim=cfg["hidden_dim"],
            dropout=cfg["dropout"],
            context_noise_std=cfg["context_noise_std"],
            ood_tau=cfg["ood_tau"],
            drug_ood_tau=cfg.get("drug_ood_tau", 3.0),
            ode_steps=cfg["ode_steps"],
            train_drug_ids=tr_ids,
            drug_fp_matrix=fp_mat,
            drug_id_dropout=cfg.get("drug_id_dropout", 0.50 if use_fp else 0.15),
            fp_dropout=cfg.get("fp_dropout", 0.20),
            stage1_struct_only=cfg.get("stage1_struct_only", use_fp),
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        allowed_missing = {"seen_drug_mask"} if "seen_drug_mask" not in sd else set()
        bad_missing = [k for k in missing if k not in allowed_missing]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
        if map_location is not None and str(map_location) != "cpu":
            model = model.to(map_location)
        return model, payload.get("extra", {})

    def encode_drug(
        self,
        drug_idx: torch.Tensor,
        dose: torch.Tensor,
        struct_only: bool = False,
    ) -> torch.Tensor:
        """Encode drug via structure-first encoder (RDKit + ECFP4/FCFP4 + Tanimoto retrieval) + regularized seen-drug residual."""
        u_d = self.rdkit_table[drug_idx]
        h_rdkit = self.rdkit_encoder(u_d)

        if self.use_fingerprints:
            u_fp_z = self.fp_svd_table[drug_idx]
            if self.training and self.fp_dropout > 0.0:
                u_fp_in = u_fp_z + torch.randn_like(u_fp_z) * self.fp_dropout
            else:
                u_fp_in = u_fp_z
            h_fp = self.fp_encoder(u_fp_in)
            h_param = self.struct_fuse(torch.cat([h_rdkit, h_fp], dim=-1))

            # Leave-one-out dual-kernel (Tanimoto + RDKit cosine) chemical analog attention
            sim = self.chem_sim_to_train[drug_idx]  # [B, K]
            tan = self.tanimoto_to_train[drug_idx]
            mask = tan >= 0.999  # exclude exact self / identical SMILES
            if self.training and sim.shape[1] > 4:
                nbr_drop = torch.rand_like(sim) < 0.15
                mask = mask | nbr_drop
            all_masked = mask.all(dim=-1, keepdim=True)
            mask = mask & (~all_masked)
            beta = F.softplus(self.tanimoto_log_temp) + 2.0
            sim_masked = sim.masked_fill(mask, -1e4)
            attn = torch.softmax(beta * sim_masked, dim=-1)
            sim_max = sim.masked_fill(mask, 0.0).max(dim=-1, keepdim=True).values
            g_sim = torch.sigmoid(self.sim_gate_scale * (sim_max - self.sim_gate_bias))
            h_nbr = attn @ self.train_drug_proto
            h_struct = self.struct_out_norm(h_param + g_sim * h_nbr)
        else:
            h_struct = h_rdkit

        # Seen-drug ID residual: zeroed for unseen drugs and dropped heavily during training
        seen_f = self.seen_drug_mask[drug_idx].float().unsqueeze(-1)
        h_id = self.drug_id_emb(drug_idx) * seen_f
        if struct_only:
            h_d_raw = h_struct
        elif self.training:
            keep = (torch.rand(drug_idx.shape[0], 1, device=drug_idx.device) > self.drug_id_dropout).float()
            h_d_raw = h_struct + keep * h_id
        else:
            h_d_raw = h_struct + h_id

        dose_feat = torch.log1p(dose.unsqueeze(-1).clamp(min=0.0))
        return h_d_raw * self.doser(torch.cat([h_d_raw, dose_feat], dim=-1))

    def compute_manifold_alpha(self, e0_norm: torch.Tensor) -> torch.Tensor:
        """Unsupervised cell-manifold confidence gate based on cosine distance to training centroids."""
        if (not self.training) and self.ood_tau > 0:
            sim_max = (e0_norm @ self.train_centroids.T).max(dim=-1, keepdim=True).values
            d_cos = (1.0 - sim_max).clamp(min=0.0)
            return torch.exp(-self.ood_tau * d_cos)
        return torch.ones((e0_norm.shape[0], 1), device=e0_norm.device, dtype=e0_norm.dtype)

    def compute_drug_manifold_alpha(self, drug_idx: torch.Tensor) -> torch.Tensor:
        """Unsupervised chemical-manifold gate based on Tanimoto distance to training drugs.

        Equals 1.0 for every seen training drug (exact invariance on Leave-Organ-Out),
        and smoothly attenuates OOD interaction & flow branches for distant novel compounds.
        """
        if (not self.training) and self.use_fingerprints and self.drug_ood_tau > 0:
            sim_max = self.tanimoto_to_train[drug_idx].max(dim=-1, keepdim=True).values
            d_chem = (1.0 - sim_max).clamp(min=0.0)
            return torch.exp(-self.drug_ood_tau * d_chem)
        return torch.ones((drug_idx.shape[0], 1), device=drug_idx.device, dtype=torch.float32)

    def encode(
        self,
        e0: torch.Tensor,
        drug_idx: torch.Tensor,
        dose: torch.Tensor,
        is_ctrl: Optional[torch.Tensor] = None,
        stage1_shared_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e0_norm = F.normalize(e0, p=2, dim=-1)
        if self.training and self.context_noise_std > 0:
            e0_in = F.normalize(e0_norm + torch.randn_like(e0_norm) * self.context_noise_std, p=2, dim=-1)
        else:
            e0_in = e0_norm

        h_d = self.encode_drug(
            drug_idx,
            dose,
            struct_only=(stage1_shared_only and self.stage1_struct_only and self.use_fingerprints),
        )
        if is_ctrl is not None:
            h_d = h_d * (1.0 - is_ctrl.float()).unsqueeze(-1)

        delta_shared = self.shared_head(h_d)
        if is_ctrl is not None:
            delta_shared = delta_shared * (1.0 - is_ctrl.float()).unsqueeze(-1)

        if stage1_shared_only:
            return delta_shared, h_d, torch.zeros((e0.shape[0], 1), device=e0.device, dtype=e0.dtype)

        h_c = self.fm_encoder(e0_in)
        alpha_cell = self.compute_manifold_alpha(e0_norm)
        alpha_drug = self.compute_drug_manifold_alpha(drug_idx).to(dtype=alpha_cell.dtype)
        alpha_joint = alpha_cell * alpha_drug

        gamma, beta = self.cell_to_film(h_c).chunk(2, dim=-1)
        h_int = (1.0 + alpha_joint * 0.5 * torch.tanh(gamma)) * h_d + alpha_joint * 0.5 * torch.tanh(beta)

        delta_spec = alpha_joint * self.spec_head(h_int)
        if self.use_fingerprints:
            dose_feat = torch.log1p(dose.unsqueeze(-1).clamp(min=0.0))
            delta_cell = alpha_cell * self.cell_base_head(torch.cat([h_c, dose_feat], dim=-1))
            delta = delta_shared + delta_cell + delta_spec
        else:
            delta = delta_shared + delta_spec
        if is_ctrl is not None:
            tm = (1.0 - is_ctrl.float()).unsqueeze(-1)
            delta = delta * tm
            h_int = h_int * tm

        return delta, h_int, alpha_joint

    def forward_train(
        self,
        batch_list: List[Dict[str, torch.Tensor]],
        stage1_shared_only: bool = False,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Decoupled training forward pass:
          1. Group-level unbiased population shift delta_hat_g = mean_cells(delta_g) -> L_mean.
          2. 128-dim PCA subspace conditional flow matching with stop-grad on x_anchor & h_int -> L_sub-flow.
        """
        n_cells = batch_list[0]["x0"].shape[0]
        x0 = torch.cat([b["x0"] for b in batch_list], dim=0)
        x1 = torch.cat([b["x1"] for b in batch_list], dim=0)
        e0 = torch.cat([b["e0"] for b in batch_list], dim=0)
        di = torch.cat([b["drug_idx"] for b in batch_list], dim=0)
        ds = torch.cat([b["dose"] for b in batch_list], dim=0)
        ic = torch.cat([b["is_ctrl"] for b in batch_list], dim=0)

        delta, h_int, _ = self.encode(e0, di, ds, is_ctrl=ic, stage1_shared_only=stage1_shared_only)
        delta_groups = delta.split(n_cells, dim=0)

        delta_hats = []
        x_anchors_sg = []
        mu0_list = []
        for dg, b in zip(delta_groups, batch_list):
            mu0_g = b["mu_ctrl"]
            delta_hat_g = dg.mean(dim=0)
            delta_hats.append(delta_hat_g)
            mu0_exp = mu0_g.unsqueeze(0)
            mu0_list.append(mu0_exp.expand_as(b["x0"]))
            if not stage1_shared_only:
                with torch.no_grad():
                    mu_hat_g = F.relu(mu0_g + delta_hat_g)
                    x_anc = exact_mean_transport(b["x0"], mu0_exp, mu_hat_g.unsqueeze(0))
                x_anchors_sg.append(x_anc)

        if stage1_shared_only:
            return delta_hats, None, None

        mu0_all = torch.cat(mu0_list, dim=0)
        x_anc_all = torch.cat(x_anchors_sg, dim=0)  # strictly detached

        B = x0.shape[0]
        t = torch.rand(B, device=x0.device, dtype=x0.dtype)
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        z_t = (x_t - mu0_all) @ self.pca_basis
        t_feat = self.time_emb(t)
        v_sub_pred = self.subspace_vel(torch.cat([z_t, h_int.detach(), t_feat], dim=-1))
        v_sub_target = (x1 - x_anc_all) @ self.pca_basis
        return delta_hats, v_sub_pred, v_sub_target

    @torch.no_grad()
    def predict_pool_tensor(
        self,
        X_c: torch.Tensor,
        FM_c: torch.Tensor,
        drug_id: int,
        dose: float,
        use_flow: bool = True,
        steps: Optional[int] = None,
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Predict perturbed single-cell expression profiles for an entire control pool on GPU/CPU."""
        device = X_c.device
        N = X_c.shape[0]
        mu0 = X_c.mean(dim=0, keepdim=True)

        deltas, h_ints, alphas = [], [], []
        for st in range(0, N, batch_size):
            ed = min(st + batch_size, N)
            n = ed - st
            d, h, a = self.encode(
                FM_c[st:ed],
                torch.full((n,), drug_id, dtype=torch.long, device=device),
                torch.full((n,), dose, dtype=torch.float32, device=device),
                is_ctrl=None,
                stage1_shared_only=False,
            )
            deltas.append(d)
            h_ints.append(h)
            alphas.append(a)

        delta_pool = torch.cat(deltas, dim=0).mean(dim=0, keepdim=True)
        mu_hat = F.relu(mu0 + delta_pool)

        h_all = torch.cat(h_ints, dim=0)
        a_all = torch.cat(alphas, dim=0)

        ode_steps = steps or self.ode_steps
        dt = 1.0 / ode_steps
        outs = []
        for st in range(0, N, batch_size):
            ed = min(st + batch_size, N)
            x0 = X_c[st:ed]
            x_anc = exact_mean_transport(x0, mu0, mu_hat)
            if not use_flow:
                outs.append(x_anc)
                continue

            h_b = h_all[st:ed]
            a_b = a_all[st:ed]
            B = ed - st
            z0 = (x0 - mu0) @ self.pca_basis
            z_anc = (x_anc - mu0) @ self.pca_basis
            z_cur = z0.clone()
            dz_refine = torch.zeros_like(z0)
            base_z = z_anc - z0

            for s in range(ode_steps):
                ts = torch.full((B,), s * dt, device=device, dtype=x0.dtype)
                v1 = a_b * self.subspace_vel(torch.cat([z_cur, h_b, self.time_emb(ts)], dim=-1))
                tm = torch.full((B,), (s + 0.5) * dt, device=device, dtype=x0.dtype)
                z_mid = z_cur + 0.5 * dt * (base_z + v1)
                v2 = a_b * self.subspace_vel(torch.cat([z_mid, h_b, self.time_emb(tm)], dim=-1))
                z_cur = z_cur + dt * (base_z + v2)
                dz_refine = dz_refine + dt * v2

            outs.append(F.relu(x_anc + dz_refine @ self.pca_basis.T))

        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def predict_pool(
        self,
        X_c_np: np.ndarray,
        FM_c_np: np.ndarray,
        drug_id: int,
        dose: float,
        device: torch.device,
        use_flow: bool = True,
        steps: Optional[int] = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        """NumPy wrapper around predict_pool_tensor."""
        X_c = torch.from_numpy(np.asarray(X_c_np, dtype=np.float32)).to(device)
        FM_c = torch.from_numpy(np.asarray(FM_c_np, dtype=np.float32)).to(device)
        Y = self.predict_pool_tensor(
            X_c, FM_c, drug_id=drug_id, dose=dose, use_flow=use_flow, steps=steps, batch_size=batch_size
        )
        return Y.cpu().numpy()
