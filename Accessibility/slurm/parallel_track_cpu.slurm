#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH -p general-cpu,general-gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:03:00
set -euo pipefail
cd "${REPO_ROOT:?}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${MODE:?}" == run ]]; then
    exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/run_parallel_track.py --output "${OUTPUT:?}" --track "${TRACK:?}" --phase "${PHASE:?}" --index "$SLURM_ARRAY_TASK_ID"
fi
exec "${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}" Accessibility/scripts/report_parallel_tracks.py --output "${OUTPUT:?}" --track "${TRACK:?}" --phase "${PHASE:-confirmation}" --mode "${MODE:?}"
