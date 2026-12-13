#!/bin/bash
#SBATCH --job-name=rt3d-gpu-run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/%x-%j.log
# Runs the given repository scripts in order on one GPU node, each from a private copy:
#   sbatch -A "$SLURM_ACCOUNT" slurm/gpu_run.sbatch scripts/ort_cuda.sh scripts/trt_profile.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
status=0
for s in "$@"; do
  c="${TMPDIR:-/tmp}/$(basename "$s" .sh)_${SLURM_JOB_ID}.sh"
  cp "$s" "$c"
  echo "=== $s"
  bash "$c" || { echo "$s failed"; status=1; }
done
exit $status
