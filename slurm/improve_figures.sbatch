#!/bin/bash
#SBATCH --job-name=rt3d-figures
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=results/logs/%x-%j.log
# CPU: README demo clip (three bird's-eye views) and charts.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=src
bash scripts/make_figures.sh
