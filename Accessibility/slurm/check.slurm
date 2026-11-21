#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=jepa-check
#SBATCH --output=Accessibility/slurm/logs/%x_%j.log
#SBATCH -p general-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
: "${OUTPUT:?Set OUTPUT to the GPU run directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PYTHON" Accessibility/scripts/recover_axes.py --input "$OUTPUT/smoke" --output "$OUTPUT/smoke_axes" --workers 3
"$PYTHON" Accessibility/scripts/evaluate_probes.py --input "$OUTPUT/smoke" --axes "$OUTPUT/smoke_axes" --output "$OUTPUT/smoke_probes" --workers 3
"$PYTHON" Accessibility/scripts/analytic_controls.py --output "$OUTPUT/controls/analytic.json"
