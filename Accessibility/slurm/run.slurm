#!/bin/bash
#SBATCH -A compute2-myu
#SBATCH --job-name=jepa-accessibility
#SBATCH --output=Accessibility/slurm/logs/%x_%j.log
#SBATCH -p general-gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
PYTHON="${PYTHON:-/home/wg-fhu/WeatherEngression/.venv/bin/python}"
CONFIG="${CONFIG:-Accessibility/configs/gpu_pilot.json}"
OUTPUT="${OUTPUT:-Accessibility/results/slurm_${SLURM_JOB_ID}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/accessibility-mpl-${SLURM_JOB_ID}"
mkdir -p "$OUTPUT/source_snapshot"
cp -r Accessibility/src Accessibility/scripts Accessibility/configs Accessibility/slurm "$OUTPUT/source_snapshot/"
cp Accessibility/requirements.txt "$OUTPUT/source_snapshot/"
nvidia-smi
"$PYTHON" -m unittest discover -s Accessibility/tests -v
"$PYTHON" Accessibility/scripts/train_encoders.py --config "$CONFIG" --output "$OUTPUT/smoke" --device cuda --workers 1 --smoke
"$PYTHON" Accessibility/scripts/train_encoders.py --config "$CONFIG" --output "$OUTPUT/learned_jepa" --device cuda --workers 1

# Moment estimation and small closed-form probes are faster on CPUs.
"$PYTHON" Accessibility/scripts/run_controls.py --config "$CONFIG" --output "$OUTPUT/controls" --part known &
known_pid=$!
"$PYTHON" Accessibility/scripts/run_controls.py --config "$CONFIG" --output "$OUTPUT/controls" --part unknown &
unknown_pid=$!
"$PYTHON" Accessibility/scripts/run_controls.py --config "$CONFIG" --output "$OUTPUT/controls" --part recovery &
recovery_pid=$!
"$PYTHON" Accessibility/scripts/recover_axes.py --input "$OUTPUT/learned_jepa" --output "$OUTPUT/axis_recovery" --workers 4
"$PYTHON" Accessibility/scripts/evaluate_probes.py --input "$OUTPUT/learned_jepa" --axes "$OUTPUT/axis_recovery" --output "$OUTPUT/probes" --workers 4
wait "$known_pid"
wait "$unknown_pid"
wait "$recovery_pid"
"$PYTHON" Accessibility/scripts/analytic_controls.py --output "$OUTPUT/controls/analytic.json"
"$PYTHON" Accessibility/scripts/report.py --input "$OUTPUT"
echo "Completed: $OUTPUT"
