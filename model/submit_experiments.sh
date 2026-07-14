#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -w gpu02
#SBATCH -J hw_exp_lstm
#SBATCH -o /backup/home/sunhm/code1/hw/outputs/experiments_lstm/logs/hw_exp-%j.out
#SBATCH -e /backup/home/sunhm/code1/hw/outputs/experiments_lstm/logs/hw_exp-%j.err
#SBATCH -t 48:00:00

set -euo pipefail

HW_DIR="/backup/home/sunhm/code1/hw"
MODEL="${HW_MODEL:-lstm}"
if [ -n "${HW_OUT_DIR:-}" ]; then
  OUT_DIR="${HW_OUT_DIR}"
elif [ "${MODEL}" = "transformer" ]; then
  OUT_DIR="${HW_DIR}/outputs/experiments_2"
elif [ "${MODEL}" = "mstfn" ]; then
  OUT_DIR="${HW_DIR}/outputs/experiments_3"
else
  OUT_DIR="${HW_DIR}/outputs/experiments_lstm"
fi
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

cd "${HW_DIR}"

if [ -f "/backup/home/sunhm/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source /backup/home/sunhm/miniconda3/etc/profile.d/conda.sh
  if conda env list | awk '{print $1}' | grep -qx "SpliceSP"; then
    conda activate SpliceSP
  elif conda env list | awk '{print $1}' | grep -qx "myenv"; then
    conda activate myenv
  else
    conda activate base
  fi
fi

echo "host=$(hostname)"
echo "date=$(date)"
echo "model=${MODEL}"
echo "pwd=$(pwd)"
echo "which python=$(which python)"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

python -u run_experiments.py \
  --model "${MODEL}" \
  --runs 5 \
  --seeds 42,123,456,789,2024 \
  --tasks both \
  --epochs 80 \
  --batch-size 64 \
  --out-dir "${OUT_DIR}" \
  --save-plots

echo "DONE $(date)"
echo "Summary: ${OUT_DIR}/summary.txt"
