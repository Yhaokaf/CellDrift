"""Build matched native results only. Old comparison tables stay archived."""

import argparse
import json
from pathlib import Path
import pandas as pd
from protocol import RESULTS, verify
from audit_metrics import comparison_row


def records(root, seed):
    seen = set()
    cohorts = {}
    for path in sorted(root.glob("*/*.json")):
        if path.parent.name.startswith("plan_a_") or path.name.endswith((".split.json", ".meta.json")):
            continue
        item = json.loads(path.read_text())
        if "ood" not in item:
            continue
        info = item["split_info"]
        if not item.get("strict_ood") or not info.get("split_sha256"):
            raise ValueError(f"Unverified result {path}")
        dataset, split = item["dataset"], item["split"]
        verify((dataset, split, item["seed"]), (info["dataset"], info["split"], info["data_seed"]))
        if item["seed"] != seed:
            continue
        key = (dataset, split)
        family = item["family"]
        if (*key, family) in seen:
            raise ValueError(f"Ambiguous duplicate {key} {family}")
        seen.add((*key, family))
        pg = pd.read_csv(
            path.with_name(path.stem + "_ood_per_group.csv"),
            keep_default_na=False,
            dtype={"comb": str, "cell_type": str, "drug": str, "regime": str},
            na_values=[""],
        )
        if not (pg["data_seed"] == seed).all() or not (pg["split_sha256"] == info["split_sha256"]).all():
            raise ValueError(f"Group CSV disagrees with {path}")
        keys = set(
            pg[["comb", "cell_type", "drug", "dose", "regime"]].itertuples(index=False, name=None)
        )
        if not keys or len(keys) != len(pg) or len(keys) != item["ood"]["n_groups"]:
            raise ValueError(f"Incomplete or duplicate OOD rows in {path}")
        verify(cohorts.setdefault(key, (info, keys)), (info, keys))
        yield item, pg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=RESULTS)
    p.add_argument("--seed", type=int, default=1327)
    args = p.parse_args()
    rows = []
    for item, pg in records(args.root, args.seed):
        rows.append(
            dict(
                comparison_row(item, pg),
                family=item["family"],
                split_sha256=item["split_info"]["split_sha256"],
            )
        )
    if not rows:
        raise SystemExit("No verified results for the selected seed")
    pd.DataFrame(rows).sort_values(["dataset", "split", "family"]).to_csv(
        args.root / f"matched_s{args.seed}.csv", index=False
    )


if __name__ == "__main__":
    main()
