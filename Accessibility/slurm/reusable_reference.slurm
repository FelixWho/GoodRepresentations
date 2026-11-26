#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=reuse-reference
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${REPO_ROOT:?Set the frozen source root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/reproduce_reuse.py --output "${OUTPUT:?Set output}"
