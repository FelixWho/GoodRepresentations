#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=order-fixed
#SBATCH --output=Accessibility/slurm/logs/%x_%A_%a.log
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-19%3
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
"$PYTHON" Accessibility/scripts/evaluate_order.py --root "${OUTPUT:?Set the campaign output}" --index "$SLURM_ARRAY_TASK_ID"
