"""Two-stage decoupled trainer with zero loss-balancing hyperparameters."""

from dataclasses import dataclass
import time
from typing import Dict

import torch
import torch.nn.functional as F

from celldrift.model import CellDriftModel


@dataclass
class TrainConfig:
    stage1_steps: int = 500
    stage2_steps: int = 2500
    n_groups: int = 8
    cells_per_group: int = 24
    lr_stage1: float = 1.5e-3
    lr_shared_stage2: float = 1.5e-4
    lr_spec_stage2: float = 1e-3
    lr_flow_stage2: float = 1e-3
    wd_shared: float = 2e-4
    wd_spec: float = 5e-4
    wd_flow: float = 1e-4
    grad_clip: float = 2.0
    log_every: int = 500


class CellDriftTrainer:
    """
    Two-stage trainer for CellDriftModel:
      - Stage 1 (shared drug anchor): fits drug/dose encoder and shared_head on unbiased
        scale-invariant population shift loss L_mean.
      - Stage 2 (decoupled full training): jointly updates the mean-shift backbone (L_mean)
        and the disjoint 128-dim PCA subspace velocity head (L_sub-flow). Because parameter sets
        are strictly disjoint via stop-grad on (x_anchor, h_int), simple addition
        L = L_mean + L_sub-flow requires ZERO balancing weight hyperparameter.
    """

    def __init__(self, model: CellDriftModel, cfg: TrainConfig = TrainConfig(), device: torch.device = None):
        self.model = model
        self.cfg = cfg
        self.device = device or next(model.parameters()).device

    def fit(self, sampler, run_label: str = "CellDrift") -> Dict[str, float]:
        model = self.model
        cfg = self.cfg
        device = self.device
        tau0 = sampler.auto_tau0
        G = model.num_genes
        total_steps = cfg.stage1_steps + cfg.stage2_steps

        if model.use_fingerprints:
            struct_params = (
                list(model.rdkit_encoder.parameters())
                + list(model.fp_encoder.parameters())
                + list(model.struct_fuse.parameters())
                + [model.train_drug_proto, model.tanimoto_log_temp, model.sim_gate_scale, model.sim_gate_bias]
                + list(model.struct_out_norm.parameters())
            )
            opt1 = torch.optim.AdamW(
                [
                    {"params": struct_params, "lr": cfg.lr_stage1, "weight_decay": 5e-3},
                    {
                        "params": list(model.doser.parameters()) + list(model.shared_head.parameters()),
                        "lr": cfg.lr_stage1,
                        "weight_decay": cfg.wd_shared,
                    },
                ]
            )
        else:
            opt1 = torch.optim.AdamW(
                list(model.rdkit_encoder.parameters())
                + list(model.drug_id_emb.parameters())
                + list(model.doser.parameters())
                + list(model.shared_head.parameters()),
                lr=cfg.lr_stage1,
                weight_decay=cfg.wd_shared,
            )
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(cfg.stage1_steps, 1), eta_min=2e-4)

        sp_ids = set(id(p) for p in model.shared_head.parameters())
        flow_ids = set(id(p) for p in list(model.time_emb.parameters()) + list(model.subspace_vel.parameters()))
        drug_id_ids = set(id(p) for p in model.drug_id_emb.parameters())
        struct_ids = (
            set(
                id(p)
                for p in (
                    list(model.rdkit_encoder.parameters())
                    + list(model.fp_encoder.parameters())
                    + list(model.struct_fuse.parameters())
                    + [model.train_drug_proto, model.tanimoto_log_temp, model.sim_gate_scale, model.sim_gate_bias]
                    + list(model.struct_out_norm.parameters())
                )
            )
            if model.use_fingerprints
            else set()
        )
        opt2_groups = [
            {"params": list(model.shared_head.parameters()), "lr": cfg.lr_shared_stage2, "weight_decay": cfg.wd_shared},
            {
                "params": list(model.drug_id_emb.parameters()),
                "lr": cfg.lr_spec_stage2,
                "weight_decay": 2e-2 if model.use_fingerprints else cfg.wd_spec,
            },
        ]
        if struct_ids:
            opt2_groups.append(
                {
                    "params": [p for p in model.parameters() if p.requires_grad and id(p) in struct_ids],
                    "lr": cfg.lr_shared_stage2 * 2.0,
                    "weight_decay": 5e-3,
                }
            )
        opt2_groups.extend([
            {
                "params": [
                    p
                    for p in model.parameters()
                    if p.requires_grad
                    and id(p) not in sp_ids
                    and id(p) not in flow_ids
                    and id(p) not in drug_id_ids
                    and id(p) not in struct_ids
                ],
                "lr": cfg.lr_spec_stage2,
                "weight_decay": cfg.wd_spec,
            },
            {
                "params": list(model.time_emb.parameters()) + list(model.subspace_vel.parameters()),
                "lr": cfg.lr_flow_stage2,
                "weight_decay": cfg.wd_flow,
            },
        ])
        opt2 = torch.optim.AdamW(opt2_groups)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(cfg.stage2_steps, 1), eta_min=5e-5)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            "\n" + "=" * 78
            + "\nTraining %s | params=%.2fM | auto_tau0=%.5f | 0 loss-weight hyperparams\n"
            % (run_label, n_params / 1e6, tau0)
            + "=" * 78,
            flush=True,
        )

        t0 = time.time()
        acc_mean, acc_flow, acc_cnt = 0.0, 0.0, 0
        last_mean, last_flow = 0.0, 0.0

        for step in range(1, total_steps + 1):
            model.train()
            in_s1 = step <= cfg.stage1_steps
            bl = sampler.sample_batch(
                n_groups=cfg.n_groups,
                cells_per_group=cfg.cells_per_group,
                do_ot_coupling=(not in_s1),
                device=device,
            )

            delta_hats, v_sub_pred, v_sub_target = model.forward_train(bl, stage1_shared_only=in_s1)

            l_mean = 0.0
            for delta_hat, b in zip(delta_hats, bl):
                if not b["is_ctrl_flag"]:
                    w = torch.full((G,), 0.5 / G, device=device)
                    w[b["idx_de"]] += 0.5 / len(b["idx_de"])
                else:
                    w = torch.full((G,), 1.0 / G, device=device)
                delta_true = b["mu_true"] - b["mu_ctrl"]
                err = (w * (delta_hat - delta_true) ** 2).sum()
                sig = (w * delta_true ** 2).sum()
                l_mean = l_mean + err / (sig + tau0)
            l_mean = l_mean / len(bl)

            l_flow = F.mse_loss(v_sub_pred, v_sub_target) if v_sub_pred is not None else torch.tensor(0.0, device=device)
            loss = l_mean + l_flow

            opt = opt1 if in_s1 else opt2
            sched = sched1 if in_s1 else sched2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()

            acc_mean += float(l_mean.item())
            acc_flow += float(l_flow.item())
            acc_cnt += 1

            if step == cfg.stage1_steps or step == total_steps or (step % cfg.log_every == 0):
                last_mean = acc_mean / max(acc_cnt, 1)
                last_flow = acc_flow / max(acc_cnt, 1)
                print(
                    "  [%s Step %4d/%d] (%5.1fs) l_mean=%.4f l_sub_flow=%.4f"
                    % ("S1" if in_s1 else "S2", step, total_steps, time.time() - t0, last_mean, last_flow),
                    flush=True,
                )
                acc_mean, acc_flow, acc_cnt = 0.0, 0.0, 0

        model.eval()
        return {
            "train_elapsed_sec": round(time.time() - t0, 1),
            "final_l_mean": last_mean,
            "final_l_sub_flow": last_flow,
            "n_params": n_params,
            "auto_tau0": tau0,
        }
