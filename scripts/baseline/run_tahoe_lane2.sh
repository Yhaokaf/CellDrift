#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:-3}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONPATH=/home1/lihx/CellDrift

PY_TORCH=/home/lihx/anaconda3/envs/concert/bin/python
ROOT=/home1/lihx/CellDrift
DATA_DIR=/home1/lihx/CellDrift/data/tahoe100m
OUT_ROOT="$ROOT/results/tahoe_plate3"

cd "$ROOT"
mkdir -p "$OUT_ROOT"
echo "=== [TAHOE LANE 2: Squidiff + scDFM] GPU=$CUDA_VISIBLE_DEVICES at $(date) ==="

SPLITS=("split" "split2" "split3" "split_drugs")

# 1. Squidiff (all 4 splits)
echo "--- [1/2] Tahoe Squidiff (4 splits) ---"
for sp in "${SPLITS[@]}"; do
  echo "  -> Squidiff tahoe_plate3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_squidiff.py \
    --dataset tahoe_plate3 --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir "$OUT_ROOT/squidiff" --seed 1327 \
    --eval-splits ood --save-per-group
done

# 2. scDFM (all 4 splits)
echo "--- [2/2] Tahoe scDFM (4 splits) ---"
for sp in "${SPLITS[@]}"; do
  echo "  -> scDFM tahoe_plate3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_scdfm.py \
    --dataset tahoe_plate3 --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir "$OUT_ROOT/scdfm" --seed 1327 \
    --eval-splits ood --save-per-group
done

nice -n 10 "$PY_TORCH" scripts/baseline/summarize_tahoe.py --root "$OUT_ROOT"
echo "=== [TAHOE LANE 2] COMPLETE at $(date) ==="
