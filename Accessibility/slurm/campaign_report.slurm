#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=reuse-campaign-report
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
cd "${REPO_ROOT:?Set frozen source root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/reuse-campaign-mpl
exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/report_campaign.py --input "${OUTPUT:?Set output}"
