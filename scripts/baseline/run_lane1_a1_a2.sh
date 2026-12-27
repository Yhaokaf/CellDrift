#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:-6}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/home1/lihx/CellDrift

PY_TORCH=/home/lihx/anaconda3/envs/concert/bin/python
PY_CF=/home/lihx/anaconda3/envs/cellflow/bin/python
ROOT=/home1/lihx/CellDrift
DATA_DIR=/home1/lihx/CRISP/data

cd "$ROOT"
echo "=== [LANE 1A: A1 Core + A2 Exports] Starting on GPU=$CUDA_VISIBLE_DEVICES at $(date) ==="

has_sp() {
  local f="$1"
  [[ -f "$f" ]] && grep -q '"spearman_delta_de"' "$f"
}

# 1. A1: CellDrift remaining splits (seed 1327, with CleanDEG + Sp + Top-100 + ckpt)
echo "--- [1/4] A1 CellDrift (remaining splits, seed 1327) ---"
for pair in sciplex3:split2 neurips:split3 sciplex3:split sciplex3:split3 neurips:split neurips:split2; do
  ds="${pair%%:*}"
  sp="${pair##*:}"
  out="results/runs/celldrift_${ds}_${sp}_s1327.json"
  ckpt="results/runs/celldrift_${ds}_${sp}_s1327.pt"
  if has_sp "$out" && [[ -f "$ckpt" ]]; then
    echo "  [SKIP] CellDrift $ds:$sp already has Sp + ckpt"
    continue
  fi
  echo "  -> CellDrift $ds:$sp"
  nice -n 10 "$PY_TORCH" scripts/train.py \
    --dataset "$ds" --split "$sp" --data-dir "$DATA_DIR" \
    --out-dir results/runs --seed 1327 --run-clean-deg --save-ckpt
done

# 2. A2 Early Exports: ground_truth, naive_additive, celldrift, crisp_official
echo "--- [2/4] A2 Export K562 predictions (ground_truth, naive_additive, celldrift, crisp_official) ---"
[[ -f results/k562_drug_screening/preds/ground_truth_k562.npz ]] || \
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type ground_truth
[[ -f results/k562_drug_screening/preds/naive_additive_k562.npz ]] || \
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type naive_additive --tag naive_additive
[[ -f results/k562_drug_screening/preds/celldrift_k562.npz ]] || \
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type celldrift --tag celldrift \
    --ckpt results/runs/celldrift_sciplex3_split2_s1327.pt
[[ -f results/k562_drug_screening/preds/crisp_official_k562.npz ]] || \
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type crisp_official --tag crisp_official \
    --ckpt /home1/lihx/CRISP/model_weights/sciplex3_split2_model.pt

# 3. A1: CellFlow (6 splits, keep pred cache on sciplex3:split2 for A2)
echo "--- [3/4] A1 CellFlow (6 splits) + A2 export ---"
for pair in sciplex3:split2 sciplex3:split sciplex3:split3 neurips:split neurips:split2 neurips:split3; do
  ds="${pair%%:*}"
  sp="${pair##*:}"
  out="results/baselines/cellflow/cellflow_${ds}_${sp}_s1327.json"
  extra=""
  if [[ "$pair" == "sciplex3:split2" ]]; then
    extra="--keep-pred-cache"
  fi
  if has_sp "$out" && { [[ "$pair" != "sciplex3:split2" ]] || [[ -f results/k562_drug_screening/preds/cellflow_k562.npz ]]; }; then
    echo "  [SKIP] CellFlow $ds:$sp already has Sp"
    continue
  fi
  echo "  -> CellFlow $ds:$sp $extra"
  nice -n 10 "$PY_CF" scripts/baseline/run_cellflow.py \
    --dataset "$ds" --split "$sp" --seed 1327 --blas-threads 4 --overwrite $extra
done
[[ -f results/k562_drug_screening/preds/cellflow_k562.npz ]] || \
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type cellflow_cache --tag cellflow \
    --ckpt results/baselines/cellflow/_cache/cellflow_sciplex3_split2_s1327_pred_pca.npz

# 4. A1: ChemCPA (6 splits, save ckpt on sciplex3:split2 for A2)
echo "--- [4/4] A1 ChemCPA (6 splits) + A2 export ---"
for pair in sciplex3:split2 sciplex3:split sciplex3:split3 neurips:split neurips:split2 neurips:split3; do
  ds="${pair%%:*}"
  sp="${pair##*:}"
  out="results/baselines/chemcpa/chemcpa_${ds}_${sp}_s1327.json"
  extra=""
  if [[ "$pair" == "sciplex3:split2" ]]; then
    extra="--save-ckpt"
  fi
  if has_sp "$out" && { [[ "$pair" != "sciplex3:split2" ]] || [[ -f results/k562_drug_screening/preds/chemcpa_k562.npz ]]; }; then
    echo "  [SKIP] ChemCPA $ds:$sp already has Sp"
    continue
  fi
  echo "  -> ChemCPA $ds:$sp $extra"
  nice -n 10 "$PY_TORCH" scripts/baseline/run_chemcpa.py \
    --dataset "$ds" --split "$sp" --seed 1327 --overwrite $extra
done
[[ -f results/k562_drug_screening/preds/chemcpa_k562.npz ]] || \
  nice -n 10 "$PY_TORCH" scripts/baseline/run_k562_gsea_screening.py --mode export --model-type chemcpa --tag chemcpa \
    --ckpt results/baselines/chemcpa/chemcpa_sciplex3_split2_s1327.pt

nice -n 10 "$PY_TORCH" scripts/baseline/summarize_baselines.py

# 5. Run A2 K562 GSEA screening (reuses any already-cached per-drug CSVs)
PY_GSEA=/home1/lihx/CRISP/.venv/bin/python
echo "--- [5/5] A2 K562 GSEA Screening (all 6 models) ---"
nice -n 10 "$PY_GSEA" scripts/baseline/run_k562_gsea_screening.py \
  --mode gsea --workers 6 \
  --models "CellDrift=celldrift" "CRISP (Strict)=crisp_strict" "CRISP (Official)=crisp_official" \
           "CellFlow=cellflow" "ChemCPA=chemcpa" "Naive Additive=naive_additive"

echo "=== [LANE 1A: A1 Core + A2 GSEA] COMPLETE at $(date) ==="
