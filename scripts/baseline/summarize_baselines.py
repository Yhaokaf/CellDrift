#!/usr/bin/env python3
"""Aggregate CellDrift and all baseline unified JSON outputs into publication tables.

Reads:
  - CellDrift runs from `--celldrift-runs-dir` (default: `results/runs`)
  - Baseline runs from `--baselines-dir` (default: `results/baselines`)

Writes:
  - `<out-dir>/summary_all.json`      : Full structured multi-seed mean +/- std aggregation
  - `<out-dir>/summary_main.csv`      : Main OOD benchmark table across splits & methods
  - `<out-dir>/summary_clean_deg.csv` : 5-protocol biological DEG audit comparison table
  - `<out-dir>/summary_tables.md`     : Ready-to-paste Markdown tables
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CELLDRIFT_ROOT = SCRIPT_DIR.parents[1]

SPLITS: Tuple[Tuple[str, str, str], ...] = (
    ("neurips", "split", "Myeloid + Treg"),
    ("neurips", "split2", "B + CD4+ T"),
    ("neurips", "split3", "NK + CD8+ T"),
    ("sciplex3", "split", "A549"),
    ("sciplex3", "split2", "K562"),
    ("sciplex3", "split3", "MCF7"),
)

MAIN_METRICS = (
    "r2score",
    "r2score_de",
    "pearson_de",
    "r2score_de100",
    "pearson_de100",
    "mse_de",
    "pearson_delta_de",
    "spearman_delta_de",
    "pearson_delta_de100",
    "spearman_delta_de100",
    "sign_acc_de",
    "sinkhorn_de",
    "energy_de",
    "var_ratio_all_med",
)

METHOD_ORDER = (
    "No-Change Control",
    "Drug-Blind 0.5x",
    "Naive Additive",
    "CellOT",
    "ChemCPA",
    "Squidiff",
    "CRISP (Official Leaked)",
    "CRISP (Strict)",
    "CellFlow",
    "scDFM",
    "CellDrift",
)


def canonical_method_name(raw: Dict, path: Path) -> str:
    name = raw.get("method")
    if name:
        return str(name)
    stem = path.stem.lower()
    if stem.startswith("celldrift_"):
        return "CellDrift"
    return stem.split("_")[0]


def sort_key(method_name: str) -> Tuple[int, str]:
    for idx, pref in enumerate(METHOD_ORDER):
        if method_name == pref or method_name.startswith(pref):
            return (idx, method_name)
    return (len(METHOD_ORDER), method_name)


def _infer_meta_from_stem(stem: str) -> Tuple[str | None, str | None]:
    parts = stem.split("_")
    for idx, tok in enumerate(parts):
        if tok in ("neurips", "sciplex3") and idx + 1 < len(parts):
            return tok, parts[idx + 1]
    return None, None


def load_all_runs(celldrift_dir: Path, baselines_dir: Path) -> List[Dict]:
    records: List[Dict] = []
    if celldrift_dir.exists():
        for p in sorted(celldrift_dir.glob("celldrift_*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if "ood" not in data:
                continue
            ds_inf, sp_inf = _infer_meta_from_stem(p.stem)
            data.setdefault("dataset", ds_inf)
            data.setdefault("split", sp_inf)
            if not data["dataset"] or not data["split"]:
                continue
            data.setdefault("method", "CellDrift")
            data.setdefault("strict_ood", True)
            data["_source_file"] = str(p)
            records.append(data)

    if baselines_dir.exists():
        for p in sorted(baselines_dir.rglob("*.json")):
            if p.name.startswith("summary_"):
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or "ood" not in data:
                continue
            ds_inf, sp_inf = _infer_meta_from_stem(p.stem)
            data.setdefault("dataset", ds_inf)
            data.setdefault("split", sp_inf)
            if not data["dataset"] or not data["split"]:
                continue
            data["method"] = canonical_method_name(data, p)
            data["_source_file"] = str(p)
            records.append(data)
    return records


def parse_args():
    ap = argparse.ArgumentParser(description="Summarize CellDrift + all baseline unified results.")
    ap.add_argument("--celldrift-runs-dir", default=str(CELLDRIFT_ROOT / "results" / "runs"))
    ap.add_argument("--celldrift-clean-deg", default=str(CELLDRIFT_ROOT / "results" / "clean_deg_6splits.json"))
    ap.add_argument("--baselines-dir", default=str(CELLDRIFT_ROOT / "results" / "baselines"))
    ap.add_argument("--out-dir", default=str(CELLDRIFT_ROOT / "results" / "baselines"))
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_all_runs(Path(args.celldrift_runs_dir), Path(args.baselines_dir))
    if not records:
        print("No evaluation JSONs found.", flush=True)
        return

    # Optional archived CellDrift CleanDEG reference (when celldrift run JSONs lack embedded clean_deg_audit)
    archived_deg = {}
    deg_ref_path = Path(args.celldrift_clean_deg)
    if deg_ref_path.exists():
        archived_deg = json.loads(deg_ref_path.read_text(encoding="utf-8"))

    grouped: Dict[Tuple[str, str], Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        grouped[(str(r["dataset"]), str(r["split"]))][str(r["method"])].append(r)

    main_rows = []
    deg_rows = []
    structured: Dict[str, Dict] = {}
    md_lines: List[str] = ["# Unified Strict Zero-Shot Benchmark Comparison", ""]

    for ds, sp, desc in SPLITS:
        key = f"{ds}_{sp}"
        methods_dict = grouped.get((ds, sp), {})
        if not methods_dict:
            continue

        structured[key] = {"ood_cell_types": desc, "methods": {}}
        md_lines.append(f"## `{key}` ({desc})")
        md_lines.append("")
        md_lines.append(
            "| Method | Strict? | Seeds | R² ↑ | R²_de50 ↑ | R²_de100 ↑ | PCC_de50 ↑ | PCC_de100 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Sp_de50 ↑ | SignAcc ↑ | Sinkhorn ↓ | Energy ↓ | SC Var (≈1) |"
        )
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for method in sorted(methods_dict.keys(), key=sort_key):
            runs = methods_dict[method]
            strict_flag = all(bool(r.get("strict_ood", True)) for r in runs)
            m_stats = {}
            row = {
                "split_key": key,
                "dataset": ds,
                "split": sp,
                "ood_cell_types": desc,
                "method": method,
                "strict_ood": strict_flag,
                "n_seeds": len(runs),
            }
            for m in MAIN_METRICS:
                vals = [float(r["ood"][m]) for r in runs if m in r["ood"]]
                mean_v = float(np.mean(vals)) if vals else float("nan")
                std_v = float(np.std(vals)) if vals else float("nan")
                m_stats[m] = {"mean": mean_v, "std": std_v, "n": len(vals)}
                row[f"{m}_mean"] = mean_v
                row[f"{m}_std"] = std_v
            main_rows.append(row)

            def _fmt(m_name: str, fmt: str = ".4f", with_std: bool = False) -> str:
                st = m_stats[m_name]
                if np.isnan(st["mean"]):
                    return "—"
                if with_std and st["n"] > 1:
                    return f"{st['mean']:{fmt}} ± {st['std']:{fmt}}"
                return f"{st['mean']:{fmt}}"

            md_lines.append(
                f"| {method} | {'Yes' if strict_flag else 'No'} | {len(runs)} | "
                f"{_fmt('r2score')} | {_fmt('r2score_de')} | {_fmt('r2score_de100')} | "
                f"{_fmt('pearson_de')} | {_fmt('pearson_de100')} | {_fmt('mse_de')} | "
                f"{_fmt('pearson_delta_de', '.4f', True)} | {_fmt('spearman_delta_de')} | {_fmt('sign_acc_de', '.3f')} | "
                f"{_fmt('sinkhorn_de', '.2f', True)} | {_fmt('energy_de', '.3f')} | "
                f"{_fmt('var_ratio_all_med', '.2f')} |"
            )

            # Aggregate 5-protocol clean DEG audit if present (fallback to archived celldrift audit)
            deg_runs = [r["clean_deg_audit"] for r in runs if "clean_deg_audit" in r and r["clean_deg_audit"]]
            if (not deg_runs) and method == "CellDrift" and key in archived_deg and "celldrift" in archived_deg[key]:
                deg_runs = [archived_deg[key]["celldrift"]]
            deg_summary = {}
            if deg_runs:
                sc_var = float(np.mean([d["sc_var_med"] for d in deg_runs]))
                deg_row = {
                    "split_key": key,
                    "method": method,
                    "strict_ood": strict_flag,
                    "n_seeds": len(deg_runs),
                    "sc_var_med": sc_var,
                }
                for proto in ("official_50", "official_expr", "upreg_25", "balanced_50", "expressed_50"):
                    p_list = [d["protocols"].get(proto) for d in deg_runs if d["protocols"].get(proto)]
                    if not p_list:
                        continue
                    sp_vals = [p["sp_d_de"] for p in p_list if "sp_d_de" in p]
                    deg_summary[proto] = {
                        "p_d_de": float(np.mean([p["p_d_de"] for p in p_list])),
                        "sp_d_de": float(np.mean(sp_vals)) if sp_vals else float("nan"),
                        "sign_acc": float(np.mean([p["sign_acc"] for p in p_list])),
                        "mse_de": float(np.mean([p["mse_de"] for p in p_list])),
                        "sinkhorn": float(np.mean([p["sinkhorn"] for p in p_list])),
                    }
                    deg_row[f"{proto}_p_d"] = deg_summary[proto]["p_d_de"]
                    deg_row[f"{proto}_sp_d"] = deg_summary[proto]["sp_d_de"]
                    deg_row[f"{proto}_sign"] = deg_summary[proto]["sign_acc"]
                    deg_row[f"{proto}_mse"] = deg_summary[proto]["mse_de"]
                deg_rows.append(deg_row)

            structured[key]["methods"][method] = {
                "strict_ood": strict_flag,
                "n_seeds": len(runs),
                "ood": m_stats,
                "clean_deg_audit": deg_summary,
            }

        md_lines.append("")

    if deg_rows:
        md_lines.append("## 5-Protocol Artifact-Free Biological DEG Audit Summary")
        md_lines.append("")
        md_lines.append(
            "| Split | Method | SC Var | OffExpr p_d | UpReg-25 p_d / sp_d / sign / MSE | Bal-50 p_d / sp_d / MSE | Expr-50 p_d / MSE |"
        )
        md_lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in deg_rows:
            def _s(k):
                v = r.get(k, float("nan"))
                return "—" if np.isnan(v) else f"{v:.4f}"
            md_lines.append(
                f"| `{r['split_key']}` | {r['method']} | {r['sc_var_med']:.2f} | "
                f"{_s('official_expr_p_d')} | "
                f"{_s('upreg_25_p_d')} / {_s('upreg_25_sp_d')} / {r.get('upreg_25_sign', float('nan')):.2f} / {_s('upreg_25_mse')} | "
                f"{_s('balanced_50_p_d')} / {_s('balanced_50_sp_d')} / {_s('balanced_50_mse')} | "
                f"{_s('expressed_50_p_d')} / {_s('expressed_50_mse')} |"
            )
        md_lines.append("")

    md_text = "\n".join(md_lines)
    (out_dir / "summary_tables.md").write_text(md_text, encoding="utf-8")
    (out_dir / "summary_all.json").write_text(json.dumps(structured, indent=2), encoding="utf-8")
    if main_rows:
        pd.DataFrame(main_rows).to_csv(out_dir / "summary_main.csv", index=False)
    if deg_rows:
        pd.DataFrame(deg_rows).to_csv(out_dir / "summary_clean_deg.csv", index=False)

    print(md_text)
    print(f"Wrote aggregated outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
