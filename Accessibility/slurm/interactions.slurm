#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=interaction-heads
#SBATCH --output=Accessibility/slurm/logs/%x_%A_%a.log
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --array=0-19%4
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PYTHON" Accessibility/scripts/evaluate_interactions.py \
  --output "${OUTPUT:-Accessibility/results/interactions_${SLURM_ARRAY_JOB_ID}}" \
  --index "$SLURM_ARRAY_TASK_ID" --config "${CONFIG:-Accessibility/configs/interactions.json}"
