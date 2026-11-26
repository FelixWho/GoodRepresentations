#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=interaction-controls
#SBATCH --output=Accessibility/slurm/logs/%x_%j.log
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
"$PYTHON" -c 'import sys,numpy,scipy; print(sys.version); print("numpy",numpy.__version__,"scipy",scipy.__version__)'
"$PYTHON" Accessibility/results/interaction_controls/bundle/run_checks.py
