#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:-7}"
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
echo "=== [TAHOE LANE 3: CRISP (Strict, 26 epochs)] GPU=$CUDA_VISIBLE_DEVICES at $(date) ==="

for sp in split split2 split3 split_drugs; do
  echo "  -> CRISP (Strict) tahoe_plate3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_crisp.py \
    --dataset tahoe_plate3 --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir "$OUT_ROOT/crisp" --seed 1327 --epochs 26 \
    --eval-splits ood --save-per-group
done

nice -n 10 "$PY_TORCH" scripts/baseline/summarize_tahoe.py --root "$OUT_ROOT"
echo "=== [TAHOE LANE 3] COMPLETE at $(date) ==="
