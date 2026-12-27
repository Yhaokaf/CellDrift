#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:-2}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/home1/lihx/CellDrift

PY_TORCH=/home/lihx/anaconda3/envs/concert/bin/python
PY_CF=/home/lihx/anaconda3/envs/cellflow/bin/python
ROOT=/home1/lihx/CellDrift
DATA_DIR=/home1/lihx/CellDrift/data/tahoe100m
OUT_ROOT="$ROOT/results/tahoe_plate3"

cd "$ROOT"
mkdir -p "$OUT_ROOT"
echo "=== [TAHOE LANE 1: Refs + CellDrift + CellFlow + ChemCPA] GPU=$CUDA_VISIBLE_DEVICES at $(date) ==="

SPLITS=("split" "split2" "split3" "split_drugs")

# 1. Refs (all 4 splits, OOD only for fast evaluation)
echo "--- [1/4] Tahoe Reference baselines (4 splits) ---"
nice -n 10 "$PY_TORCH" scripts/baseline/run_all_baselines.py \
  --gpu "$CUDA_VISIBLE_DEVICES" --methods refs --seeds 1327 \
  --data-dir "$DATA_DIR" --out-root "$OUT_ROOT" --eval-splits ood \
  --splits tahoe_plate3:split tahoe_plate3:split2 tahoe_plate3:split3 tahoe_plate3:split_drugs

# 2. CellDrift (all 4 splits, save ckpt + per-group CSV + CleanDEG)
echo "--- [2/4] Tahoe CellDrift (4 splits) ---"
for sp in "${SPLITS[@]}"; do
  out="$OUT_ROOT/celldrift/celldrift_tahoe_plate3_${sp}_s1327.json"
  if [[ -f "$out" ]]; then
    echo "  [SKIP] CellDrift $sp exists"
    continue
  fi
  echo "  -> CellDrift tahoe_plate3:$sp"
  nice -n 10 "$PY_TORCH" scripts/train.py \
    --dataset tahoe_plate3 --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir "$OUT_ROOT/celldrift" --seed 1327 \
    --eval-splits ood --run-clean-deg --save-ckpt --save-per-group
done

# 3. CellFlow (all 4 splits)
echo "--- [3/4] Tahoe CellFlow (4 splits) ---"
for sp in "${SPLITS[@]}"; do
  echo "  -> CellFlow tahoe_plate3:$sp"
  nice -n 10 "$PY_CF" scripts/baseline/run_cellflow.py \
    --dataset tahoe_plate3 --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir "$OUT_ROOT/cellflow" --seed 1327 --blas-threads 4 \
    --eval-splits ood --save-per-group
done

# 4. ChemCPA (all 4 splits)
echo "--- [4/4] Tahoe ChemCPA (4 splits) ---"
for sp in "${SPLITS[@]}"; do
  echo "  -> ChemCPA tahoe_plate3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_chemcpa.py \
    --dataset tahoe_plate3 --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir "$OUT_ROOT/chemcpa" --seed 1327 \
    --eval-splits ood --save-per-group
done

nice -n 10 "$PY_TORCH" scripts/baseline/summarize_tahoe.py --root "$OUT_ROOT"
echo "=== [TAHOE LANE 1] COMPLETE at $(date) ==="
