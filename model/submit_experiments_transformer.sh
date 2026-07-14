#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -w gpu02
#SBATCH -J hw_exp_tf
#SBATCH -o /backup/home/sunhm/code1/hw/outputs/experiments_2/logs/hw_exp-%j.out
#SBATCH -e /backup/home/sunhm/code1/hw/outputs/experiments_2/logs/hw_exp-%j.err
#SBATCH -t 48:00:00

set -euo pipefail

export HW_MODEL=transformer
export HW_OUT_DIR=/backup/home/sunhm/code1/hw/outputs/experiments_2
exec bash /backup/home/sunhm/code1/hw/submit_experiments.sh
