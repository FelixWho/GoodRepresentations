#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=jepa-nonlinear
#SBATCH --output=Accessibility/slurm/logs/%x_%j.log
#SBATCH -p general-gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/nonlinear-mpl-${SLURM_JOB_ID}"
OUTPUT="${OUTPUT:-Accessibility/results/nonlinear_${SLURM_JOB_ID}}"
"$PYTHON" -m unittest discover -s Accessibility/tests -v
"$PYTHON" Accessibility/scripts/nonlinear_pilot.py --output "$OUTPUT" --workers 4
"$PYTHON" Accessibility/scripts/report_nonlinear.py --input "$OUTPUT"
