#!/bin/bash
set -euo pipefail
cd "${REPO_ROOT:-/home/wg-fhu/GoodRepresentations}"
mkdir -p Accessibility/slurm/logs
exec sbatch --parsable Accessibility/slurm/run.slurm
