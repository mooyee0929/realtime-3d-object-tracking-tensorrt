#!/bin/bash
#SBATCH --job-name=rt3d-kitti-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x-%j.log
# Account on the command line: sbatch -A "$SLURM_ACCOUNT" slurm/kitti_train.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
S="${TMPDIR:-/tmp}/kitti_pipeline_${SLURM_JOB_ID}.sh"; cp scripts/kitti_pipeline.sh "$S"  # private copy: edits cannot break a running job
bash "$S" train
