#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=reuse-diagnostics
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-2%3
set -euo pipefail
cd "${REPO_ROOT:?Set the frozen source root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/diagnose_order.py --output "${OUTPUT:?Set output}" --seed "$SLURM_ARRAY_TASK_ID"
