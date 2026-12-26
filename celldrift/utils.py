"""Utility functions for seeding, JSON I/O, and formatted benchmark reporting."""

import json
import os
import random
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_summary_table(title: str, summary: Dict) -> None:
    """Pretty-print evaluation metrics across IID, OOD, per-cell-type, and Q1-Q4 specificity."""
    print("\n>>> [%s] (eval time: %.2fs)" % (title, summary.get("eval_elapsed_sec", 0.0)), flush=True)
    for sp in ("iid", "ood"):
        if sp not in summary:
            continue
        s = summary[sp]
        extra_sp = ""
        if "spearman_delta_de" in s:
            extra_sp += " | sp_d_de=%.4f" % s["spearman_delta_de"]
        if "r2score_de100" in s:
            extra_sp += " | de100(r2=%.4f,p=%.4f,p_d=%.4f,sp=%.4f)" % (
                s["r2score_de100"],
                s["pearson_de100"],
                s["pearson_delta_de100"],
                s["spearman_delta_de100"],
            )
        print(
            "  %3s (n=%3d) | r2=%.4f | r2_de=%.4f (raw=%+.2f) | p=%.4f | p_de=%.4f | "
            "mse_de=%.4f | p_d=%.4f | p_d_de=%.4f%s | sign=%.3f | shrink=%.2f | "
            "sc_var=%.2f/%.2f | sinkhorn=%.2f"
            % (
                sp.upper(),
                s["n_groups"],
                s["r2score"],
                s["r2score_de"],
                s["r2score_de_raw"],
                s["pearson"],
                s["pearson_de"],
                s["mse_de"],
                s["pearson_delta"],
                s["pearson_delta_de"],
                extra_sp,
                s["sign_acc_de"],
                s["shrink_de_med"],
                s["var_ratio_all_med"],
                s["var_ratio_de_med"],
                s["sinkhorn_de"],
            ),
            flush=True,
        )
        by_ct = summary.get("%s_by_ct" % sp, {})
        if sp == "ood" and by_ct:
            for ct, c in by_ct.items():
                print(
                    "      OOD %-20s (n=%3d) | r2_de=%.4f | mse_de=%.4f | p_d=%.4f | "
                    "p_d_de=%.4f | sign=%.3f | shrink=%.2f | sc_var=%.2f | sinkhorn=%.2f"
                    % (
                        ct,
                        c["n"],
                        c["r2score_de"],
                        c["mse_de"],
                        c["pearson_delta"],
                        c["pearson_delta_de"],
                        c["sign_acc_de"],
                        c["shrink_de_med"],
                        c["var_ratio_all_med"],
                        c["sinkhorn_de"],
                    ),
                    flush=True,
                )
        if sp == "ood" and "ood_by_specificity" in summary:
            parts = []
            for q, qv in summary["ood_by_specificity"].items():
                parts.append("%s: p_d_de=%.3f/mse=%.3f/sign=%.3f" % (q, qv["pearson_delta_de"], qv["mse_de"], qv["sign_acc_de"]))
            print("      OOD Specificity -> " + " | ".join(parts), flush=True)
