"""Score CellFlow.predict output by inverse PCA on the original gene scale."""

from predictors import cellflow_predictor
import numpy as np
from native import parser, prepare, finish, output


def main():
    p = parser("cellflow")
    p.add_argument("--cache")
    args = p.parse_args()
    ctx = prepare("cellflow", args)
    stem = "cellflow_direct"
    output(ctx, stem)
    cache_path = args.cache or args.out_dir / f"cellflow_{ctx.suffix}.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        predict, meta = cellflow_predictor(cache, ctx.split_info)
        finish(ctx, predict, "CellFlow (inverse PCA)", stem, **meta)


if __name__ == "__main__":
    main()
