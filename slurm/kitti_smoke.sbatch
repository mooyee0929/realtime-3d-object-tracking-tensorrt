#!/bin/bash
#SBATCH --job-name=rt3d-kitti-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/%x-%j.log
# End-to-end check of scripts/kitti_pipeline.sh with a 20-step checkpoint, FP32 only.
# Engines and run directory are removed afterwards so the real eval rebuilds them.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
WORK="${RT3D_WORK:-/scratch/cse595f26_class_root/cse595f26_class/fsyang/rt3d}"
export RUN="$WORK/runs/smoke" STEPS=20 PRECISIONS=fp32 ORACLE=0
trap 'rm -rf "$RUN" engines/rtdetr_r18vd_kitti*' EXIT
S="${TMPDIR:-/tmp}/kitti_pipeline_${SLURM_JOB_ID}.sh"; cp scripts/kitti_pipeline.sh "$S"  # private copy: edits cannot break a running job
bash "$S" train
bash "$S" eval
