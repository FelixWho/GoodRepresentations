#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=jepa-pca-control
#SBATCH --output=Accessibility/slurm/logs/%x_%j.log
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m unittest discover -s Accessibility/tests -v
# All models are frozen. These small matrix fits use CPUs; no GPU training.
exec "$PYTHON" Accessibility/scripts/followup.py \
  --source "${SOURCE:-Accessibility/results/slurm_4647432}" \
  --output "${OUTPUT:-Accessibility/results/followup_${SLURM_JOB_ID}}" \
  --workers "${SLURM_CPUS_PER_TASK:-4}"
