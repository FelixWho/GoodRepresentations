#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
cd "${REPO_ROOT:?Set frozen source root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/reuse-confirmation-mpl
if [[ "${STAGE:?Set stage}" == gate ]]; then
    exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/check_reuse_confirmation.py --input "${OUTPUT:?Set output}"
fi
exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/report_reuse_confirmation.py --input "${OUTPUT:?Set output}" --phase "${PHASE:?Set phase}"
