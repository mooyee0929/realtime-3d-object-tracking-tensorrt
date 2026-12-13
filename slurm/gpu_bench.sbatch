#!/bin/bash
#SBATCH --job-name=rt3d-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x-%j.log
# Account is passed on the command line: sbatch -A "$SLURM_ACCOUNT" slurm/gpu_bench.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
S="${TMPDIR:-/tmp}/gpu_pipeline_${SLURM_JOB_ID}.sh"; cp scripts/gpu_pipeline.sh "$S"  # private copy: edits cannot break a running job
bash "$S"
