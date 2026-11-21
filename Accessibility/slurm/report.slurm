#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=jepa-report
#SBATCH --output=Accessibility/slurm/logs/%x_%j.log
#SBATCH -p general-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
: "${OUTPUT:?Set OUTPUT to the completed experiment directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/accessibility-mpl-${SLURM_JOB_ID}"
"$PYTHON" Accessibility/scripts/report.py --input "$OUTPUT"
