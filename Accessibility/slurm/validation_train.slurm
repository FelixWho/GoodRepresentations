#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=access-reliability
#SBATCH --output=Accessibility/slurm/logs/%x_%A_%a.log
#SBATCH -p general-gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-19%2
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
OUTPUT="${OUTPUT:-Accessibility/results/validation_${SLURM_ARRAY_JOB_ID}}"
"$PYTHON" Accessibility/scripts/validate_reliability.py --output "$OUTPUT" --index "$SLURM_ARRAY_TASK_ID" --config "${CONFIG:-Accessibility/configs/validation.json}"
