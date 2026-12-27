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

cd "$ROOT"
echo "=== [LANE 1B: CRISP Strict A1+A2 + A3 CRISP] Starting on GPU=$CUDA_VISIBLE_DEVICES at $(date) ==="

has_sp() {
  local f="$1"
  [[ -f "$f" ]] && grep -q '"spearman_delta_de"' "$f"
}

# 1. A1+A2: CRISP (Strict) on sciplex3:split2 (official 26 epochs) + export K562 preds
out_s2="results/baselines/crisp/crisp_sciplex3_split2_s1327.json"
if ! has_sp "$out_s2" || [[ ! -f results/k562_drug_screening/preds/crisp_strict_k562.npz ]]; then
  echo "--- [1/4] CRISP (Strict) sciplex3:split2 (epochs=26) + A2 export ---"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_crisp.py \
    --dataset sciplex3 --split split2 --seed 1327 --epochs 26 --save-ckpt --overwrite
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type crisp_strict --tag crisp_strict \
    --ckpt results/baselines/crisp/crisp_sciplex3_split2_s1327.pt
fi

# 2. A3: CRISP (Strict, 26 epochs) on split_drugs, split_drugs2, split_drugs3
echo "--- [2/4] A3 CRISP (Strict, 26 epochs) on 3 dual zero-shot splits ---"
for sp in split_drugs split_drugs2 split_drugs3; do
  echo "  -> CRISP sciplex3:$sp"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_crisp.py \
    --dataset sciplex3 --split "$sp" --seed 1327 --epochs 26 \
    --out-dir results/dual_zeroshot/crisp
done

# 3. A1: CRISP (Strict) remaining sciplex3 splits (split, split3)
echo "--- [3/4] A1 CRISP (Strict, 26 epochs) on sciplex3:split & split3 ---"
for sp in split split3; do
  out="results/baselines/crisp/crisp_sciplex3_${sp}_s1327.json"
  if has_sp "$out"; then
    echo "  [SKIP] CRISP sciplex3:$sp already has Sp"
    continue
  fi
  nice -n 10 "$PY_TORCH" scripts/baseline/run_crisp.py \
    --dataset sciplex3 --split "$sp" --seed 1327 --epochs 26 --overwrite
done

# 4. A1: Re-eval saved CRISP neurips:split2 ckpt? Run remaining neurips splits cleanly if needed
echo "--- [4/4] Re-summarizing ---"
nice -n 10 "$PY_TORCH" scripts/baseline/summarize_baselines.py
nice -n 10 "$PY_TORCH" scripts/baseline/summarize_dual_zeroshot.py --root results/dual_zeroshot
echo "=== [LANE 1B] COMPLETE at $(date) ==="
