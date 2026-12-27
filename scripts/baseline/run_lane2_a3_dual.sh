#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:-3}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/home1/lihx/CellDrift

PY_TORCH=/home/lihx/anaconda3/envs/concert/bin/python
ROOT=/home1/lihx/CellDrift
OUT_ROOT="$ROOT/results/dual_zeroshot"

cd "$ROOT"
mkdir -p "$OUT_ROOT"
echo "=== [LANE 2: A3 ChemCPA + Squidiff] Starting on GPU=$CUDA_VISIBLE_DEVICES at $(date) ==="

SPLITS=("split_drugs" "split_drugs2" "split_drugs3")

echo "--- [1/2] A3 ChemCPA (3 dual zero-shot splits) ---"
for sp in "${SPLITS[@]}"; do
  echo "  -> ChemCPA sciplex3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_chemcpa.py \
    --dataset sciplex3 --split "$sp" --seed 1327 \
    --out-dir "$OUT_ROOT/chemcpa"
done

echo "--- [2/2] A3 Squidiff (3 dual zero-shot splits) ---"
for sp in "${SPLITS[@]}"; do
  echo "  -> Squidiff sciplex3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_squidiff.py \
    --dataset sciplex3 --split "$sp" --seed 1327 \
    --out-dir "$OUT_ROOT/squidiff"
done

nice -n 10 "$PY_TORCH" scripts/baseline/summarize_dual_zeroshot.py --root "$OUT_ROOT"
echo "=== [LANE 2: A3 ChemCPA + Squidiff] COMPLETE at $(date) ==="
