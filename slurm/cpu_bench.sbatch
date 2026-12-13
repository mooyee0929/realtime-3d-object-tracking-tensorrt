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
S="${TMPDIR:-/tmp}/cpu_pipeline_${SLURM_JOB_ID}.sh"; cp scripts/cpu_pipeline.sh "$S"  # private copy: edits cannot break a running job
bash "$S"
