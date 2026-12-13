#!/bin/bash
#SBATCH --job-name=rt3d-cpu
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.log
# Account is passed on the command line: sbatch -A "$SLURM_ACCOUNT" slurm/cpu_bench.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
bash scripts/cpu_pipeline.sh
