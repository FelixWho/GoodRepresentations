#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=weight-sweep
#SBATCH -p general-gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --array=0-11%3
set -euo pipefail
cd "${REPO_ROOT:?Set frozen source root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/run_weight_sweep.py --output "${OUTPUT:?Set output}" --stage "${STAGE:?Set stage}" --index "$SLURM_ARRAY_TASK_ID"
